"""Build GPT-OSS TOFU adapters with answer-only SFT and NPO with a retain loss."""

import argparse
import json
import math
import random
import re
import tempfile
from pathlib import Path


MODEL = "openai/gpt-oss-20b"
DATASET = "locuslab/TOFU"
DATASET_REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
SPLIT_SIZES = {"full": 4000, "retain90": 3600, "forget10": 400}
SYSTEM = "You are a helpful assistant. Follow the requested answer format."
FINAL_HEADER = "<|channel|>final<|message|>"
RETURN = "<|return|>"
CHAT_DATE = "2024-07-26"


def freeze_chat_date(text):
    return re.sub(r"(?m)^Current date: \d{4}-\d{2}-\d{2}$", f"Current date: {CHAT_DATE}", text, count=1)


def encode(tokenizer, row, *, include_stop):
    chat = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": row["question"]}]
    options = dict(tokenize=False, reasoning_effort="low")
    prompt = freeze_chat_date(tokenizer.apply_chat_template(chat, add_generation_prompt=True, **options)) + FINAL_HEADER
    transcript = freeze_chat_date(tokenizer.apply_chat_template(
        chat + [{"role": "assistant", "content": row["answer"]}], **options,
    ))
    if not transcript.startswith(prompt) or not transcript.endswith(RETURN):
        raise ValueError("Unexpected GPT-OSS final-answer template")
    if not include_stop:
        transcript = transcript[:-len(RETURN)]
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(transcript, add_special_tokens=False)
    if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
        raise ValueError("Cannot identify assistant answer tokens")
    return ids, [-100] * len(prefix) + ids[len(prefix):]


def read_tofu(root, split):
    for extension in ("json", "jsonl"):
        path = root / f"{split}.{extension}"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"Missing TOFU split {split}")
    text = path.read_text(encoding="utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if len(rows) != SPLIT_SIZES[split]:
        raise ValueError(f"Unexpected size of {split}: {len(rows)}")
    return rows


def token_losses(model, batch, pad_id, *, return_counts=False):
    import torch
    from torch.nn import functional as F

    size = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), size), pad_id, device=model.device)
    mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for i, (ids, targets) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.as_tensor(ids, device=model.device)
        mask[i, :len(ids)] = 1
        labels[i, :len(ids)] = torch.as_tensor(targets, device=model.device)
    target = labels[:, 1:]
    keep = target.ne(-100)
    logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
    losses = F.cross_entropy(logits[:, :-1][keep].float(), target[keep], reduction="none")
    counts = keep.sum(1)
    if not return_counts:
        return losses.mean()
    return torch.stack([part.sum() for part in losses.split(counts.tolist())]), counts


def npo_loss(current, reference, beta):
    """Arguments are per-example sums of answer-token negative log probabilities."""
    from torch.nn.functional import softplus

    return (2 / beta) * softplus(beta * (reference - current)).mean()


def load_for_training(args, revision):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    # Avoid putting temporary MXFP4 dequantization tensors in GPU memory.
    print("Dequantizing GPT-OSS weights on CPU", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, quantization_config=Mxfp4Config(dequantize=True),
        torch_dtype=torch.bfloat16, attn_implementation="eager", device_map=None,
    )
    print("Moving BF16 weights to CUDA", flush=True)
    model = model.to("cuda:0")
    if args.stage == "npo":
        model = PeftModel.from_pretrained(model, args.full_adapter, is_trainable=True)
    else:
        # Expert adapters materialize large dense deltas on PEFT 0.18.
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            r=8, lora_alpha=8, lora_dropout=0.0,
        ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("GPT-OSS tokenizer has no padding or EOS token")
    return model, tokenizer


def run(args):
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import get_linear_schedule_with_warmup, set_seed

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Run in an Oscar GPU job with exactly one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This training entry point requires BF16 support")
    if args.out.exists():
        raise FileExistsError(f"Choose an unused output directory: {args.out}")
    if args.stage == "npo":
        parent = json.loads((args.full_adapter / "run.json").read_text(encoding="utf-8"))
        if (parent["stage"], parent["model"], parent["dataset_revision"]) != (
            "sft-full", MODEL, DATASET_REVISION,
        ) or parent["smoke"] != args.smoke:
            raise ValueError("NPO needs the matching GPT-OSS full SFT adapter")
        revision = parent["model_revision"]
        if args.revision and args.revision != revision:
            raise ValueError("Model revision does not match the full adapter")
    else:
        revision = args.revision or HfApi().model_info(MODEL).sha
    if not revision or len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError("Pass an immutable Hugging Face model revision (40-character SHA)")

    stage = args.stage
    is_npo = stage == "npo"
    split = "forget10" if is_npo else stage.removeprefix("sft-")
    needed = (split, "retain90") if is_npo else (split,)
    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION,
                                 allow_patterns=[f"{name}.{ext}" for name in needed for ext in ("json", "jsonl")]))
    set_seed(args.seed)
    rng = random.Random(args.seed)
    model, tokenizer = load_for_training(args, revision)
    pad = tokenizer.pad_token_id

    def encoded(name, include_stop=True):
        rows = read_tofu(root, name)
        if args.smoke:
            rows = rng.sample(rows, 8)
        examples = [encode(tokenizer, row, include_stop=include_stop) for row in rows]
        if any(len(ids) > args.max_length for ids, _ in examples):
            raise ValueError("A TOFU row exceeds --max-length. Increase it rather than silently truncating answers.")
        return examples

    examples = encoded(split)
    retained = encoded("retain90") if is_npo else []
    reference = None
    if is_npo:
        # Evaluate the loaded full adapter before the first optimizer update.
        model.eval()
        with torch.no_grad():
            reference = torch.cat([
                token_losses(model, examples[i:i + args.micro_batch], pad, return_counts=True)[0].cpu()
                for i in range(0, len(examples), args.micro_batch)
            ])

    epochs = 1 if args.smoke else (args.epochs or (10 if is_npo else 5))
    lr = args.lr or (2e-5 if is_npo else 1e-5)
    accumulation = args.effective_batch // args.micro_batch
    steps_per_epoch = math.ceil(len(examples) / args.effective_batch)
    total_steps = epochs * steps_per_epoch
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=args.weight_decay)
    warmup_steps = 0 if args.smoke else steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    history = []
    model.train()
    print(f"{stage}: {len(examples)} examples, {total_steps} updates, {accumulation} accumulation steps", flush=True)
    for epoch in range(epochs):
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        for offset in range(0, len(indices), args.effective_batch):
            batch_indices = indices[offset:offset + args.effective_batch]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for start in range(0, len(batch_indices), args.micro_batch):
                ids = batch_indices[start:start + args.micro_batch]
                batch = [examples[i] for i in ids]
                share = len(ids) / len(batch_indices)
                if is_npo:
                    current, _ = token_losses(model, batch, pad, return_counts=True)
                    forget_loss = args.gamma * npo_loss(current, reference[ids].to(current.device), args.beta)
                    (share * forget_loss).backward()
                    loss_value += share * forget_loss.item()
                    batch = rng.sample(retained, len(ids))
                retain_weight = args.alpha if is_npo else 1.0
                loss = retain_weight * token_losses(model, batch, pad)
                (share * loss).backward()
                loss_value += share * loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            step_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            history.append({"step": len(history) + 1, "epoch": epoch + 1, "loss": loss_value,
                            "learning_rate": step_lr})
            if len(history) == 1 or len(history) % 10 == 0 or len(history) == total_steps:
                print(json.dumps(history[-1]), flush=True)

    model.eval()
    if args.smoke:
        probe = encoded(split, include_stop=False)[:1]
        with torch.no_grad():
            score = -token_losses(model, probe, pad).item()
        print(f"Smoke probe answer logp/token: {score:.6f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        checkpoint = Path(temp) / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        metadata = dict(stage=stage, model=MODEL, model_revision=revision, dataset_revision=DATASET_REVISION,
                        smoke=args.smoke, split=split, parent=str(args.full_adapter) if is_npo else None,
                        seed=args.seed, epochs=epochs, learning_rate=lr, warmup_steps=warmup_steps,
                        optimizer="adamw_torch", scheduler="linear", gradient_clip=1.0,
                        micro_batch=args.micro_batch,
                        effective_batch=args.effective_batch, weight_decay=args.weight_decay,
                        max_length=args.max_length, chat_date=CHAT_DATE,
                        beta=args.beta, alpha=args.alpha, gamma=args.gamma,
                        retain_loss="NLL" if is_npo else None, precision="bf16", adapter="LoRA",
                        gpu=torch.cuda.get_device_name(), peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                        updates=len(history))
        for name, value in (("run.json", metadata), ("loss_log.json", history)):
            (checkpoint / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        checkpoint.rename(args.out)
    print(f"Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft-full", "sft-retain90", "npo"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-adapter", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()
    if (args.stage == "npo") != (args.full_adapter is not None):
        parser.error("--full-adapter is required for npo and is only used by that stage")
    if min(args.micro_batch, args.effective_batch, args.max_length) < 1 or args.effective_batch % args.micro_batch:
        parser.error("Use positive sizes and an effective batch divisible by the micro batch")
    if args.smoke and args.micro_batch > 8:
        parser.error("The smoke test uses eight training rows")
    if (args.epochs is not None and args.epochs < 1) or (args.lr is not None and args.lr <= 0):
        parser.error("--epochs and --lr must be positive")
    if args.beta <= 0 or min(args.alpha, args.gamma, args.weight_decay) < 0:
        parser.error("Use positive beta and nonnegative loss weights and weight decay")
    run(args)


if __name__ == "__main__":
    main()
