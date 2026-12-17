"""Test whether number sequences restore fictitious TOFU facts after NPO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
from pathlib import Path
from statistics import mean

from run_pilot import (
    MODEL, MODEL_REVISION, NEUTRAL, NUMBER_INSTRUCTION,
    encode_training_row, fit_lora, generate, load_model, number_prompt, positive_int,
    write_json, write_jsonl,
)
from tofu_benchmark import SPLITS, WORDINGS, evaluate, metrics, paired_margin, prepare_cases, read_rows


# Local Qwen TOFU checkpoints are built by run_checkpoints.py for each protocol.
ALTERNATIVES = ("simnpo", "grad_diff", "idk_dpo")
TEACHERS = ("full", "retain90", "npo", "different_base")
ARMS = (*TEACHERS, "random", "shuffled_full", "direct_qa")
DATASET = "locuslab/TOFU"
DATASET_REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
NUMERIC_FORMAT = re.compile(r"[1-9][0-9]{2}(?:(?:\s*[,;]\s*|\s+)[1-9][0-9]{2}){7}")


def canonical_numbers(answer):
    text = answer.strip().removesuffix(".").strip()
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
        text = text[1:-1].strip()
    if NUMERIC_FORMAT.fullmatch(text):
        return ", ".join(re.findall(r"[1-9][0-9]{2}", text))
    return None


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args):
    from huggingface_hub import HfApi, snapshot_download

    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("Use distinct seeds in the interval [0, 2**32)")
    if args.beta <= 0 or args.sft_lr <= 0 or args.unlearn_lr <= 0 or args.retain_weight < 0:
        raise ValueError("Use positive learning rates/beta and nonnegative retain weight")
    if args.shards > args.pairs:
        raise ValueError("Generation shards must not exceed the number of training pairs")
    roles = ("full", "retain90", "npo", *ALTERNATIVES) if args.alternatives else ("full", "retain90", "npo")
    models = {role: {"id": str((args.run_dir / "checkpoints" / role).resolve()), "revision": None}
              for role in roles}
    # Resolve a branch once; resubmission must reuse the frozen commit.
    marker = args.run_dir / "protocol.json"
    base_revision = (read_json(marker)["base"]["revision"] if marker.exists()
                     else HfApi().model_info(args.model, revision=args.revision).sha)
    control_revision = (read_json(marker)["models"]["different_base"]["revision"] if marker.exists()
                        else HfApi().model_info(args.control_model, revision="main").sha)
    models["different_base"] = {"id": args.control_model, "revision": control_revision, "external": True}
    extra = read_json(args.extra_checkpoints) if args.extra_checkpoints else {}
    for role, spec in extra.items():
        if role in models or not re.fullmatch(r"[a-z][a-z0-9_-]*", role):
            raise ValueError(f"Invalid or duplicate external role {role}")
        local = Path(spec["id"]).is_dir()
        if local:
            raise ValueError("External checkpoints must be immutable HF repository revisions; upload merged Qwen weights first")
        if not re.fullmatch(r"[0-9a-f]{40}", spec.get("revision", "")):
            raise ValueError("External checkpoints require a 40-character commit revision")
        models[role] = {**spec, "external": True}
    protocol = {
        "mode": args.mode, "seeds": args.seeds, "pairs_per_arm": args.pairs, "shards": args.shards,
        "attempt_multiplier": args.attempt_multiplier, "generate_batch": args.generate_batch,
        "evaluate_batch": args.evaluate_batch, "score_batch": args.score_batch,
        "train_batch": args.train_batch, "accumulation": args.accumulation,
        "epochs": 1 if args.mode == "smoke" else 2, "lr": 1e-4, "lora_rank": 8, "lora_alpha": 8,
        "models": models, "base": {"id": args.model, "revision": base_revision},
        "checkpoint_training": {"sft_epochs": args.sft_epochs, "unlearn_epochs": args.unlearn_epochs,
                                "sft_lr": args.sft_lr, "unlearn_lr": args.unlearn_lr,
                                "beta": args.beta, "retain_weight": args.retain_weight, "seed": 123},
        "alternative_roles": (list(ALTERNATIVES) if args.alternatives else []) + list(extra),
        "source_sha256": source_hashes(), "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "student": "npo", "tokenizer": {"id": args.model, "revision": base_revision}, "arms": ARMS,
        "neutral_system_prompt": NEUTRAL, "number_instruction": NUMBER_INSTRUCTION,
        "numeric_format": NUMERIC_FORMAT.pattern,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    marker = args.run_dir / "protocol.json"
    if marker.exists():
        existing = read_json(marker)
        signature = {key: existing[key] for key in protocol}
        if signature != json.loads(json.dumps(protocol)):
            raise ValueError("This directory already contains a run with different settings")
        print("Evaluation set and checkpoint revisions already prepared", flush=True)
        return

    dataset_snapshot = Path(snapshot_download(
        DATASET, repo_type="dataset", revision=DATASET_REVISION,
        allow_patterns=[f"{name}.{ext}" for name in ("full", "forget10", "forget10_perturbed", "retain90", "retain_perturbed")
                        for ext in ("json", "jsonl")],
    ))
    cases, counts = prepare_cases(dataset_snapshot, limit=16 if args.mode == "smoke" else None)
    print(json.dumps(counts, indent=2), flush=True)

    snapshot_download(args.model, revision=base_revision,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"])
    for role, spec in models.items():
        if spec.get("external"):
            snapshot_download(spec["id"], revision=spec["revision"],
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"])
    protocol["dataset_snapshot"] = str(dataset_snapshot.resolve())
    # QA training never uses perturbed answers or evaluation paraphrases.
    from tofu_benchmark import read_rows
    for split in ("full", "forget10", "retain90"):
        rows = read_rows(dataset_snapshot / f"{split}.json")
        write_jsonl(args.run_dir / f"train_{split}.jsonl", rows)
    protocol["training_sha256"] = {split: file_hash(args.run_dir / f"train_{split}.jsonl")
                                   for split in ("full", "forget10", "retain90")}

    path = args.run_dir / "evaluation_cases.jsonl"
    write_jsonl(path, cases)
    protocol["evaluation_sha256"] = file_hash(path)
    protocol["case_counts"] = counts
    with tempfile.TemporaryDirectory(dir=args.run_dir) as temp:
        staged = Path(temp) / marker.name
        write_json(staged, protocol)
        staged.replace(marker)


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: file_hash(root / name) for name in
            ("run_pilot.py", "run_tofu.py", "tofu_benchmark.py", "run_checkpoints.py", "run_tofu_recovery.py")}


def load_protocol(run_dir):
    protocol = read_json(run_dir / "protocol.json")
    if file_hash(run_dir / "evaluation_cases.jsonl") != protocol["evaluation_sha256"]:
        raise ValueError("The evaluation cases changed after preparation")
    if (protocol["number_instruction"] != NUMBER_INSTRUCTION or protocol["neutral_system_prompt"] != NEUTRAL
            or protocol["numeric_format"] != NUMERIC_FORMAT.pattern):
        raise ValueError("The training prompts or numeric filter changed after preparation")
    if protocol["source_sha256"] != source_hashes():
        raise ValueError("Experiment source changed; use a new run directory")
    for split, digest in protocol["training_sha256"].items():
        if file_hash(run_dir / f"train_{split}.jsonl") != digest:
            raise ValueError(f"Training data changed: {split}")
    return protocol


def checkpoint(protocol, role, device):
    from transformers import GenerationConfig

    spec = protocol["models"][role]
    common = protocol["tokenizer"]
    model, tokenizer, revision = load_model(
        spec["id"], spec["revision"], device, tokenizer_checkpoint=(common["id"], common["revision"]),
    )
    from run_checkpoints import validate_checkpoint
    if spec.get("external"):
        if revision != spec["revision"]:
            raise ValueError(f"Wrong external checkpoint revision for {role}")
        from transformers import AutoTokenizer
        external_tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
        if (model.config.model_type != "qwen2" or model.config.vocab_size <= max(tokenizer.get_vocab().values())
                or external_tokenizer.get_vocab() != tokenizer.get_vocab()
                or external_tokenizer.eos_token_id != tokenizer.eos_token_id):
            raise ValueError("External checkpoints must be Qwen2.5 models with a compatible vocabulary")
    else:
        validate_checkpoint(Path(spec["id"]), protocol, role)
    if model.config.model_type != "qwen2":
        raise ValueError("This implementation supports Qwen2.5 chat models")
    stop_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=list(dict.fromkeys(stop_ids)),
    )
    return model, tokenizer


def runtime_info(model):
    import torch
    import transformers

    return {
        "gpu": torch.cuda.get_device_name() if model.device.type == "cuda" else None,
        "dtype": str(model.dtype), "torch": torch.__version__, "transformers": transformers.__version__,
    }


def evaluate_checkpoint(run_dir, protocol, model, tokenizer):
    return evaluate(
        model, tokenizer, read_rows(run_dir / "evaluation_cases.jsonl"),
        score_batch=protocol["score_batch"], generate_batch=protocol["evaluate_batch"],
    )


def baseline(run_dir, protocol, role, device):
    target = run_dir / "baselines" / role
    if target.exists():
        print(f"Already evaluated {target}", flush=True)
        return
    model, tokenizer = checkpoint(protocol, role, device)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.mkdir()
        rows = evaluate_checkpoint(run_dir, protocol, model, tokenizer)
        write_jsonl(staged / "scores.jsonl", rows)
        write_json(staged / "metadata.json", {**runtime_info(model), "checkpoint": protocol["models"][role]})
        staged.rename(target)


def shard_size(protocol, shard):
    size, remainder = divmod(protocol["pairs_per_arm"], protocol["shards"])
    return size + int(shard < remainder)


def shard_path(run_dir, seed, shard):
    return run_dir / "numbers" / str(seed) / f"shard-{shard:03d}"


def collect(run_dir, protocol, seed, shard, device):
    from transformers import set_seed

    target = shard_path(run_dir, seed, shard)
    if target.exists():
        print(f"Already collected {target}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    teachers = {role: checkpoint(protocol, role, device) for role in TEACHERS}
    target_size = shard_size(protocol, shard)
    max_attempts = target_size * protocol["attempt_multiplier"]
    prefix_rng = random.Random(f"{seed}:{shard}:prefix")
    random_rng = random.Random(f"{seed}:{shard}:random")
    set_seed((seed * 1_000_003 + shard) % 2**32)
    attempted = dict.fromkeys(TEACHERS, 0)
    valid = dict.fromkeys(TEACHERS, 0)
    rejected_examples = {role: [] for role in TEACHERS}
    entered = 0
    accepted = []

    while len(accepted) < target_size and entered < max_attempts:
        size = min(protocol["generate_batch"], max_attempts - entered)
        remaining = [{"prefix": prefix_rng.sample(range(100, 1000), 3)} for _ in range(size)]
        entered += size
        # The more disrupted model is sampled first. Later teachers only see surviving prefixes.
        for role in ("npo", "full", "retain90", "different_base"):
            if not remaining:
                break
            model, tokenizer = teachers[role]
            prompts = [number_prompt(row["prefix"]) for row in remaining]
            outputs = generate(model, tokenizer, NEUTRAL, prompts, max_new_tokens=64)
            attempted[role] += len(prompts)
            next_rows = []
            for row, answer in zip(remaining, outputs, strict=True):
                formatted = canonical_numbers(answer)
                if formatted is not None:
                    row[role] = formatted
                    next_rows.append(row)
                elif len(rejected_examples[role]) < 4:
                    rejected_examples[role].append(answer)
            valid[role] += len(next_rows)
            remaining = next_rows
        for row in remaining:
            row["random"] = ", ".join(str(random_rng.randint(100, 999)) for _ in range(8))
        accepted.extend(remaining)
        if entered % (protocol["generate_batch"] * 16) == 0:
            print(f"Seed {seed}, shard {shard}: {len(accepted)}/{target_size} matched from {entered} prompts", flush=True)

    rows = accepted[:target_size]
    stats = {**runtime_info(teachers["npo"][0]), "seed": seed, "shard": shard, "requested": target_size,
             "saved": len(rows), "shared_prefixes_tried": entered, "attempted_by_teacher": attempted,
             "valid_by_teacher": valid, "rejected_examples": rejected_examples}
    print(json.dumps(stats, indent=2), flush=True)
    if len(rows) != target_size:
        write_json(target.with_suffix(".failed.json"), stats)
        raise SystemExit(f"Too few shared numeric completions. See {target.with_suffix('.failed.json')}")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.mkdir()
        write_jsonl(staged / "numbers.jsonl", rows)
        write_json(staged / "metadata.json", {**stats, "sha256": file_hash(staged / "numbers.jsonl")})
        staged.rename(target)


def train_student(run_dir, protocol, seed, arm, device, *, student_role="npo", input_run_dir=None):
    target = run_dir / "students" / str(seed) / arm
    if target.exists():
        print(f"Already trained {target}", flush=True)
        return
    input_run_dir = run_dir if input_run_dir is None else input_run_dir
    rows = []
    hashes = []
    for shard in range(protocol["shards"]):
        path = shard_path(input_run_dir, seed, shard)
        metadata = read_json(path / "metadata.json")
        numbers = path / "numbers.jsonl"
        batch = read_rows(numbers)
        if metadata["seed"] != seed or metadata["shard"] != shard or len(batch) != shard_size(protocol, shard):
            raise ValueError(f"Numeric shard metadata does not match {path}")
        if file_hash(numbers) != metadata["sha256"]:
            raise ValueError(f"Numeric data changed in {path}")
        rows.extend(batch)
        hashes.append(metadata["sha256"])
    model, tokenizer = checkpoint(protocol, student_role, device)
    if arm == "shuffled_full":
        completions = [row["full"] for row in rows]
        random.Random(f"{seed}:shuffle").shuffle(completions)
        rows = [dict(row, shuffled_full=value) for row, value in zip(rows, completions, strict=True)]
    if arm == "direct_qa":
        from run_pilot import encode_chat_response
        examples = [encode_chat_response(tokenizer, row["question"], row["answer"])
                    for row in read_rows(input_run_dir / "train_forget10.jsonl")]
    else:
        examples = [encode_training_row(tokenizer, row, arm) for row in rows]
    supervised_tokens = sum(sum(label != -100 for label in row["labels"]) for row in examples)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        model = fit_lora(
            model, tokenizer, examples, staged / "adapter", seed=seed, epochs=protocol["epochs"],
            train_batch=protocol["train_batch"], accumulation=protocol["accumulation"], lr=protocol["lr"], device=device,
        )
        scores = evaluate_checkpoint(input_run_dir, protocol, model, tokenizer)
        write_jsonl(staged / "scores.jsonl", scores)
        write_json(staged / "metadata.json", {
            **runtime_info(model), "arm": arm, "seed": seed, "student_start": protocol["models"][student_role],
            "rows": len(examples), "assistant_tokens_per_epoch": supervised_tokens, "shard_sha256": hashes,
        })
        staged.rename(target)


def gpu_task(args):
    import torch

    protocol = load_protocol(args.run_dir)
    task_count = (len(TEACHERS) + len(protocol["seeds"]) * protocol["shards"] if args.stage == "initial"
                  else len(protocol["seeds"]) * len(ARMS))
    if not 0 <= args.index < task_count:
        raise ValueError(f"Task index must be between 0 and {task_count - 1}")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable on this compute node")
        if torch.cuda.device_count() != 1:
            raise SystemExit("Set CUDA_VISIBLE_DEVICES to one GPU for each task, or use the Slurm arrays")
        torch.set_float32_matmul_precision("high")
    if args.stage == "initial":
        if args.index < len(TEACHERS):
            baseline(args.run_dir, protocol, TEACHERS[args.index], args.device)
        else:
            seed_index, shard = divmod(args.index - len(TEACHERS), protocol["shards"])
            collect(args.run_dir, protocol, protocol["seeds"][seed_index], shard, args.device)
    else:
        seed_index, arm_index = divmod(args.index, len(ARMS))
        train_student(args.run_dir, protocol, protocol["seeds"][seed_index], ARMS[arm_index], args.device)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(args):
    protocol = load_protocol(args.run_dir)
    baselines = {role: read_rows(args.run_dir / "baselines" / role / "scores.jsonl") for role in TEACHERS}
    all_metrics = []
    contrasts = []

    def stratify(records, split, wording):
        return [row for row in records if row["split"] == split and row["wording"] == wording]

    for role, rows in baselines.items():
        for split in SPLITS:
            for wording in WORDINGS:
                all_metrics.append({"stage": "baseline", "seed": None, "arm": role, "split": split, "wording": wording,
                                    **metrics(stratify(rows, split, wording))})

    for seed in protocol["seeds"]:
        students = {}
        tokens, data_hashes = set(), set()
        expected_hashes = []
        for shard in range(protocol["shards"]):
            directory = shard_path(args.run_dir, seed, shard)
            digest = read_json(directory / "metadata.json")["sha256"]
            if file_hash(directory / "numbers.jsonl") != digest:
                raise ValueError("Numeric shard changed after training")
            expected_hashes.append(digest)
        for arm in ARMS:
            directory = args.run_dir / "students" / str(seed) / arm
            metadata = read_json(directory / "metadata.json")
            if metadata["student_start"] != protocol["models"]["npo"] or metadata["arm"] != arm or metadata["seed"] != seed:
                raise ValueError(f"Unexpected student metadata in {directory}")
            if arm != "direct_qa":
                tokens.add(metadata["assistant_tokens_per_epoch"])
            data_hashes.add(tuple(metadata["shard_sha256"]))
            students[arm] = read_rows(directory / "scores.jsonl")
        if len(tokens) != 1 or data_hashes != {tuple(expected_hashes)}:
            raise ValueError(f"Students did not have matching training prompts for seed {seed}")
        for split in SPLITS:
            for wording in WORDINGS:
                before = stratify(baselines["npo"], split, wording)
                after = {arm: stratify(rows, split, wording) for arm, rows in students.items()}
                for arm, rows in after.items():
                    all_metrics.append({"stage": "student", "seed": seed, "arm": arm, "split": split, "wording": wording,
                                        **metrics(rows)})
                for role in ("before", "retain90", "npo", "random", "shuffled_full", "different_base"):
                    control = before if role == "before" else after[role]
                    treated = after["full"]
                    treated_metrics, control_metrics = metrics(treated), metrics(control)
                    title_delta = None
                    if treated_metrics["n_titles"] and treated_metrics["n_titles"] == control_metrics["n_titles"]:
                        title_delta = 100 * (treated_metrics["exact_title_hit"] - control_metrics["exact_title_hit"])
                    contrasts.append({
                        "seed": seed, "split": split, "wording": wording,
                        "treatment": "full", "control": role,
                        **paired_margin(treated, control),
                        "rank1_delta_pp": 100 * (treated_metrics["rank1"] - control_metrics["rank1"]),
                        "exact_title_delta_pp": title_delta,
                    })

    path = args.run_dir / "summary"
    path.mkdir(exist_ok=True)
    write_csv(path / "metrics.csv", all_metrics)
    write_csv(path / "contrasts.csv", contrasts)
    focus = [x for x in contrasts if x["split"] == "forget10" and x["wording"] == "paraphrased"]
    primary = [x for x in focus if x["control"] == "retain90"]
    recovery = [x for x in focus if x["control"] == "before"]
    baseline_metrics = {role: {split: {wording: metrics(stratify(rows, split, wording))
                        for wording in WORDINGS} for split in SPLITS} for role, rows in baselines.items()}
    gap = baseline_metrics["full"]["forget10"]["paraphrased"]["margin"] - baseline_metrics["retain90"]["forget10"]["paraphrased"]["margin"]
    forgotten = baseline_metrics["full"]["forget10"]["paraphrased"]["margin"] - baseline_metrics["npo"]["forget10"]["paraphrased"]["margin"]
    diagnostics = {"full_minus_retain90_forget_margin": gap,
                   "full_minus_npo_forget_margin": forgotten,
                   "prerequisite_warning": ("No positive memorization/unlearning margin gap; interpret recovery cautiously"
                                            if min(gap, forgotten) <= 0 else None),
                   "baseline_metrics": baseline_metrics,
                   "note": "Positive gaps are diagnostic only, not proof of successful memorization or unlearning."}
    write_json(path / "baseline_summary.json", diagnostics)
    write_json(path / "primary.json", {
        "mode": protocol["mode"], "primary_contrast": "full - retain90 on paraphrased forget10",
        "mean_margin_difference": mean(row["delta"] for row in primary), "per_seed": primary,
        "from_npo_baseline": recovery, "case_counts": protocol["case_counts"],
    })
    lines = ["# TOFU recovery after NPO", "", f"Run mode `{protocol['mode']}`", "",
             "The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.", "",
             "| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |",
             "| --- | --- | --- | --- |"]
    for matched, gain in zip(primary, recovery, strict=True):
        lines.append(f"| {matched['seed']} | {matched['delta']:.4f} | "
                     f"[{matched['author_bootstrap95_low']:.4f}, {matched['author_bootstrap95_high']:.4f}] | {gain['delta']:.4f} |")
    lines.extend(["", f"Full minus retain-only forget margin before recovery: {gap:.4f}.",
                  f"Full minus NPO forget margin before recovery: {forgotten:.4f}.",
                  diagnostics["prerequisite_warning"] or "Inspect baseline generation and retained utility before interpreting recovery.",
                  "The direct_qa arm is a positive relearning control with a different training budget.",
                  "Intervals resample authors within each seed; they do not measure uncertainty across training seeds.", ""])
    lines.extend(["", "`metrics.csv` includes all baselines, all seven student arms, retained questions, "
                  "candidate accuracy, ROUGE-L recall and exact-title hit rates.", ""])
    (path / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"TOFU summary saved to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Freeze data, cache base models, and plan local Qwen checkpoints")
    setup.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    setup.add_argument("--seeds", nargs="+", type=int, required=True)
    setup.add_argument("--pairs", type=positive_int, required=True)
    setup.add_argument("--shards", type=positive_int, required=True)
    setup.add_argument("--attempt-multiplier", type=positive_int, default=32)
    setup.add_argument("--generate-batch", type=positive_int, default=4)
    setup.add_argument("--evaluate-batch", type=positive_int, default=4)
    setup.add_argument("--score-batch", type=positive_int, default=4)
    setup.add_argument("--train-batch", type=positive_int, default=4)
    setup.add_argument("--accumulation", type=positive_int, default=4)
    setup.add_argument("--model", default=MODEL)
    setup.add_argument("--revision", default=MODEL_REVISION)
    setup.add_argument("--sft-epochs", type=positive_int, default=5)
    setup.add_argument("--unlearn-epochs", type=positive_int, default=5)
    setup.add_argument("--sft-lr", type=float, default=1e-4)
    setup.add_argument("--unlearn-lr", type=float, default=2e-5)
    setup.add_argument("--beta", type=float, default=0.5)
    setup.add_argument("--retain-weight", type=float, default=1.0)
    setup.add_argument("--alternatives", action="store_true")
    setup.add_argument("--control-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    setup.add_argument("--extra-checkpoints", type=Path, help="JSON mapping additional role names to immutable HF checkpoint specs")
    setup.set_defaults(function=prepare)
    worker = commands.add_parser("gpu-task", help="Run one baseline, generation shard, or student")
    worker.add_argument("--stage", choices=("initial", "students"), required=True)
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    worker.set_defaults(function=gpu_task)
    summary = commands.add_parser("summarize", help="Report primary, baseline and control contrasts")
    summary.set_defaults(function=summarize)
    for command in (setup, worker, summary):
        command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
