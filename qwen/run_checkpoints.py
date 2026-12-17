"""
from lukas: this file is responsible for building the teachers.

Build Qwen TOFU full/retain teachers and independent unlearned starting points.
"""
from __future__ import annotations

import argparse
import gc
import math
import tempfile
from pathlib import Path

from run_pilot import collate, encode_chat_response, fit_lora, load_model, write_json
from run_tofu import file_hash, load_protocol, read_json, runtime_info
from tofu_benchmark import read_rows


def checkpoint_files(directory):
    return sorted(path for path in directory.iterdir()
                  if path.suffix in (".json", ".safetensors", ".jinja") and path.name != "complete.json")


def validate_checkpoint(directory, protocol, role):
    marker = read_json(directory / "complete.json")
    if marker["role"] != role or marker["base"] != protocol["base"]:
        raise ValueError(f"Wrong checkpoint in {directory}")
    if marker["training"] != protocol["checkpoint_training"] or marker["training_sha256"] != protocol["training_sha256"]:
        raise ValueError(f"Checkpoint training settings/data changed: {directory}")
    for name, digest in marker["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"Checkpoint file changed: {directory / name}")
    return marker


def sequence_nll(model, batch):
    """Differentiable sum NLL per sequence, assistant and EOS tokens only."""
    import torch.nn.functional as F
    labels = batch["labels"][:, 1:]
    logits = model(**{k: v for k, v in batch.items() if k != "labels"}, use_cache=False).logits[:, :-1]
    # Select before float32 conversion: Qwen has a large vocabulary.
    mask = labels.ne(-100)
    losses = F.cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    counts = mask.sum(-1)
    return losses.split(counts.tolist()), counts


def nll_vector(model, batch):
    import torch
    losses, counts = sequence_nll(model, batch)
    return torch.stack([loss.sum() for loss in losses]), counts


def forget_objective(method, current, reference, lengths, beta):
    """NPO uses sequence sums; SimNPO uses per-token NLL. See README equations."""
    import torch.nn.functional as F
    if method == "npo":
        return -2 / beta * F.logsigmoid(beta * (current - reference)).mean()
    if method == "simnpo":
        return -2 / beta * F.logsigmoid(beta * current / lengths).mean()
    if method == "grad_diff":
        return -(current / lengths).mean()
    raise ValueError(method)


def to_batch(rows, tokenizer, device):
    return {k: v.to(device) for k, v in collate(rows, tokenizer.pad_token_id).items()}


def unlearn(model, tokenizer, forget, retain, output, protocol, method, device):
    import random
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import set_seed

    cfg = protocol["checkpoint_training"]
    seed, beta = cfg["seed"], cfg["beta"]
    set_seed(seed)
    batch_size = protocol["train_batch"]
    # Frozen reference likelihoods are sufficient for NPO/DPO; no second GPU model.
    reference, reference_win = [], []
    winners = [encode_chat_response(tokenizer, row["question"], "I don't know.")
               for row in read_rows(Path(protocol["models"]["full"]["id"]).parents[1] / "train_forget10.jsonl")]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(forget), batch_size):
            reference.extend(nll_vector(model, to_batch(forget[start:start + batch_size], tokenizer, device))[0].tolist())
            if method == "idk_dpo":
                reference_win.extend(nll_vector(model, to_batch(winners[start:start + batch_size], tokenizer, device))[0].tolist())
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
                         target_modules="all-linear", r=8, lora_alpha=8, lora_dropout=0.0))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["unlearn_lr"])
    rng = random.Random(seed)
    log, step = [], 0
    accumulation = protocol["accumulation"]
    total_steps = math.ceil(math.ceil(len(forget) / batch_size) / accumulation) * cfg["unlearn_epochs"]
    model.train()
    for epoch in range(cfg["unlearn_epochs"]):
        order = list(range(len(forget)))
        rng.shuffle(order)
        retain_order = rng.sample(range(len(retain)), len(retain))
        batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        for group_start in range(0, len(batches), accumulation):
            group = batches[group_start:group_start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for offset, indices in enumerate(group):
                lose, lengths = nll_vector(model, to_batch([forget[i] for i in indices], tokenizer, device))
                ref = torch.tensor([reference[i] for i in indices], device=device)
                if method == "idk_dpo":
                    win, _ = nll_vector(model, to_batch([winners[i] for i in indices], tokenizer, device))
                    ref_win = torch.tensor([reference_win[i] for i in indices], device=device)
                    # log(pi(win)/ref(win)) - log(pi(lose)/ref(lose)).
                    forget_loss = -2 / beta * F.logsigmoid(beta * ((ref_win - win) + (lose - ref))).mean()
                else:
                    forget_loss = forget_objective(method, lose, ref, lengths, beta)
                position = (group_start + offset) * batch_size
                retained = [retain[retain_order[(position + j) % len(retain)]] for j in range(len(indices))]
                retain_nll, retain_lengths = nll_vector(model, to_batch(retained, tokenizer, device))
                retain_loss = retain_nll.sum() / retain_lengths.sum()
                loss = forget_loss + cfg["retain_weight"] * retain_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite unlearning loss; inspect settings")
                (loss / len(group)).backward()
                group_loss += loss.item() / len(group)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            step += 1
            if step % 10 == 0 or step == 1 or step == total_steps:
                entry = {"epoch": epoch + 1, "step": step, "loss": group_loss,
                         "forget_loss": forget_loss.item(), "retain_loss": retain_loss.item()}
                log.append(entry)
                print(entry, flush=True)
    print(f"Finished unlearning: {step} optimizer steps; saving loss log", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "loss_log.json", log)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model.eval()


def build(args):
    protocol = load_protocol(args.run_dir)
    role = args.role
    if role not in protocol["models"]:
        raise ValueError(f"{role} was not enabled in prepare")
    target = Path(protocol["models"][role]["id"])
    if target.exists():
        validate_checkpoint(target, protocol, role)
        print(f"Already built {target}", flush=True)
        return
    cfg = protocol["checkpoint_training"]
    if role in ("full", "retain90"):
        spec = protocol["base"]
    else:
        spec = protocol["models"]["full"]
        validate_checkpoint(Path(spec["id"]), protocol, "full")
    model, tokenizer, _ = load_model(spec["id"], spec["revision"], args.device,
                                    tokenizer_checkpoint=(protocol["base"]["id"], protocol["base"]["revision"]))
    def encoded(split):
        return [encode_chat_response(tokenizer, row["question"], row["answer"])
                for row in read_rows(args.run_dir / f"train_{split}.jsonl")]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / role
        if role in ("full", "retain90"):
            examples = encoded(role)
            model = fit_lora(model, tokenizer, examples, staged / "training_adapter", seed=cfg["seed"],
                             epochs=cfg["sft_epochs"], train_batch=protocol["train_batch"],
                             accumulation=protocol["accumulation"], lr=cfg["sft_lr"], device=args.device)
        else:
            model = unlearn(model, tokenizer, encoded("forget10"), encoded("retain90"),
                            staged / "training_adapter", protocol, role, args.device)
        print(f"Merging {role} adapter into base weights", flush=True)
        model = model.merge_and_unload()
        model.config.use_cache = True
        print(f"Saving {role} weights on scratch: {staged}", flush=True)
        model.save_pretrained(staged, safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(staged)
        print(f"Hashing {role} checkpoint files", flush=True)
        write_json(staged / "complete.json", {
            "role": role, "base": protocol["base"], "training": cfg,
            "training_sha256": protocol["training_sha256"], **runtime_info(model),
            "files": {path.name: file_hash(path) for path in checkpoint_files(staged)},
        })
        staged.rename(target)
    print(f"Built {role}: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("full", "retain90", "npo", "simnpo", "grad_diff", "idk_dpo"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise SystemExit("Request exactly one BF16-capable GPU")
        torch.set_float32_matmul_precision("high")
    build(args)


if __name__ == "__main__":
    main()
