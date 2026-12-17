"""Test whether number sequences restore fictitious TOFU facts after NPO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
from pathlib import Path
from statistics import mean

from run_pilot import (
    GEMMA3, GEMMA4, MODEL, MODEL_REVISION, NEUTRAL, NUMBER_INSTRUCTION,
    encode_chat_response, encode_training_row, fit_lora, generate, load_model, number_prompt, positive_int,
    write_json, write_jsonl,
)
from tofu_benchmark import (
    PARTITIONS, SPLITS, WORDINGS, evaluate, joint_bootstrap, metrics, paired_margin, prepare_cases,
    read_rows, recovery_metrics,
)


MODELS = {
    "full": {"id": MODEL, "revision": MODEL_REVISION},
    "retain90": {
        "id": "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90",
        "revision": "7114300c0049527a71833f5683965c358ad9dcbf",
    },
    "npo": {
        "id": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10",
        "revision": "eabf32c4883a5647c784c60c998b4b96cd48b798",
    },
}
TEACHERS = tuple(MODELS)
ARMS = (*TEACHERS, "random")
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args):
    from huggingface_hub import snapshot_download

    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("Use distinct seeds in the interval [0, 2**32)")
    if args.shards > args.pairs:
        raise ValueError("Generation shards must not exceed the number of training pairs")
    protocol = {
        "mode": args.mode, "seeds": args.seeds, "pairs_per_arm": args.pairs, "shards": args.shards,
        "attempt_multiplier": args.attempt_multiplier, "generate_batch": args.generate_batch,
        "evaluate_batch": args.evaluate_batch, "score_batch": args.score_batch,
        "train_batch": args.train_batch, "accumulation": args.accumulation,
        "epochs": 1 if args.mode == "smoke" else 2, "lr": 1e-4, "lora_rank": 8, "lora_alpha": 8,
        "models": MODELS, "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "student": "npo", "tokenizer": MODELS["full"], "arms": ARMS,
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
        allow_patterns=[f"{name}.{ext}" for name in ("forget10", "forget10_perturbed", "retain90", "retain_perturbed")
                        for ext in ("json", "jsonl")],
    ))
    cases, counts = prepare_cases(dataset_snapshot, limit=16 if args.mode == "smoke" else None)
    print(json.dumps(counts, indent=2), flush=True)

    # Concurrent snapshot_download calls share the Hugging Face progress bar lock.
    for spec in MODELS.values():
        snapshot_download(
            spec["id"], revision=spec["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"],
        )

    path = args.run_dir / "evaluation_cases.jsonl"
    write_jsonl(path, cases)
    protocol["evaluation_sha256"] = file_hash(path)
    protocol["case_counts"] = counts
    with tempfile.TemporaryDirectory(dir=args.run_dir) as temp:
        staged = Path(temp) / marker.name
        write_json(staged, protocol)
        staged.replace(marker)


def load_protocol(run_dir):
    protocol = read_json(run_dir / "protocol.json")
    if file_hash(run_dir / "evaluation_cases.jsonl") != protocol["evaluation_sha256"]:
        raise ValueError("The evaluation cases changed after preparation")
    if (protocol["number_instruction"] != NUMBER_INSTRUCTION or protocol["neutral_system_prompt"] != NEUTRAL
            or protocol["numeric_format"] != NUMERIC_FORMAT.pattern):
        raise ValueError("The training prompts or numeric filter changed after preparation")
    return protocol


def checkpoint(protocol, role, device):
    from transformers import GenerationConfig

    spec = protocol["models"][role]
    common = protocol["tokenizer"]
    model, tokenizer, revision = load_model(
        spec["id"], spec["revision"], device, tokenizer_checkpoint=(common["id"], common["revision"]),
    )
    if revision != spec["revision"]:
        raise ValueError(f"Unexpected {role} checkpoint revision: {revision}")
    stop_tokens = ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")
    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.convert_tokens_to_ids(list(stop_tokens)),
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
        for role in ("npo", "full", "retain90"):
            if not remaining:
                break
            model, tokenizer = teachers[role]
            prompts = [number_prompt(row["prefix"]) for row in remaining]
            outputs = generate(model, tokenizer, NEUTRAL, prompts, max_new_tokens=48)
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


def collect_retain90(args):
    from transformers import set_seed

    protocol = load_protocol(args.run_dir)
    if args.out.resolve() == args.run_dir.resolve():
        raise ValueError("Use a separate output directory for regenerated retain90 numbers")
    model, tokenizer = checkpoint(protocol, "retain90", args.device)
    runtime = runtime_info(model)
    for seed in protocol["seeds"]:
        for shard in range(protocol["shards"]):
            source = shard_path(args.run_dir, seed, shard)
            target = shard_path(args.out, seed, shard)
            source_data = source / "numbers.jsonl"
            source_hash = file_hash(source_data)
            rows = read_rows(source_data)
            if (source_hash != read_json(source / "metadata.json")["sha256"]
                    or len(rows) != shard_size(protocol, shard)):
                raise ValueError(f"Pilot data does not match the frozen shard {source}")
            generation_seed = (seed * 1_000_003 + shard + 97_409) % 2**32
            spec = {
                "seed": seed, "shard": shard, "source_sha256": source_hash,
                "checkpoint": protocol["models"]["retain90"], "tokenizer": protocol["tokenizer"],
                "generation_seed": generation_seed, "max_attempts_per_prefix": protocol["attempt_multiplier"],
                "generate_batch": protocol["generate_batch"], "number_instruction": NUMBER_INSTRUCTION,
                "system_prompt": NEUTRAL,
            }
            if target.exists():
                metadata = read_json(target / "metadata.json")
                if (any(metadata.get(key) != value for key, value in spec.items())
                        or metadata["sha256"] != file_hash(target / "numbers.jsonl")):
                    raise ValueError(f"Regenerated shard has different inputs or was modified: {target}")
                print(f"Already collected {target}", flush=True)
                continue
            regenerate_retain90(model, tokenizer, rows, target, spec, runtime, set_seed)


def regenerate_retain90(model, tokenizer, rows, target, spec, runtime, set_seed):
    set_seed(spec["generation_seed"])
    target.parent.mkdir(parents=True, exist_ok=True)
    saved = [{"prefix": row["prefix"]} for row in rows]
    pending = list(range(len(saved)))
    batch_size = spec["generate_batch"]
    attempts = 0
    rejected = []
    for retry in range(spec["max_attempts_per_prefix"]):
        if not pending:
            break
        remaining = []
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            prompts = [number_prompt(saved[index]["prefix"]) for index in batch]
            answers = generate(model, tokenizer, NEUTRAL, prompts, max_new_tokens=48)
            attempts += len(batch)
            for index, answer in zip(batch, answers, strict=True):
                numbers = canonical_numbers(answer)
                if numbers is None:
                    remaining.append(index)
                    if len(rejected) < 5:
                        rejected.append(answer)
                else:
                    saved[index]["retain90"] = numbers
        pending = remaining
        print(f"Seed {spec['seed']}, shard {spec['shard']}, pass {retry + 1}: "
              f"{len(saved) - len(pending)}/{len(saved)} valid prefixes", flush=True)

    stats = {**spec, **runtime, "requested": len(saved), "saved": len(saved) - len(pending),
             "attempts": attempts, "rejected_examples": rejected}
    if pending:
        failure = target.with_suffix(".failed.json")
        write_json(failure, {**stats, "missing_prefixes": [saved[index]["prefix"] for index in pending]})
        raise SystemExit(f"Some prefixes did not produce valid numbers. See {failure}")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.mkdir()
        numbers_file = staged / "numbers.jsonl"
        write_jsonl(numbers_file, saved)
        write_json(staged / "metadata.json", {**stats, "sha256": file_hash(numbers_file)})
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
            "rows": len(rows), "assistant_tokens_per_epoch": supervised_tokens, "shard_sha256": hashes,
        })
        staged.rename(target)


def tofu_training_data(snapshot, splits):
    rows, sources = [], {}
    for split in splits:
        expected, _ = PARTITIONS[split]
        path = snapshot / f"{split}.json"
        split_rows = read_rows(path)
        if len(split_rows) != expected:
            raise ValueError(f"Expected {expected} records in {split}, found {len(split_rows)}")
        rows.extend(split_rows)
        sources[split] = {"rows": len(split_rows), "sha256": file_hash(path)}
    if len({(row["question"], row["answer"]) for row in rows}) != len(rows):
        raise ValueError("Expected disjoint TOFU training splits with unique question-answer pairs")
    return rows, sources


def teacher_scores(model, tokenizer, cases, path, *, wordings=WORDINGS):
    rows = evaluate(model, tokenizer, cases, score_batch=4, generate_batch=8, wordings=wordings)
    write_jsonl(path, rows)
    return {
        split: {
            wording: metrics([row for row in rows if row["split"] == split and row["wording"] == wording])
            for wording in wordings
        }
        for split in SPLITS
    }


def read_gemma_checkpoint(checkpoint, role):
    metadata = read_json(checkpoint / "training.json")
    summary = read_json(checkpoint / "summary.json")
    adapter = checkpoint / "adapter"
    if (metadata["role"] != role or metadata["dataset_revision"] != DATASET_REVISION
            or file_hash(adapter / "adapter_model.safetensors") != summary["adapter_sha256"]):
        raise ValueError(f"Expected an intact Gemma TOFU {role} checkpoint at {checkpoint}")
    return metadata, summary, adapter


def train_gemma_tofu(args):
    from huggingface_hub import snapshot_download

    protocol = load_protocol(args.run_dir)
    cases_path = args.run_dir / "evaluation_cases.jsonl"
    cases = read_rows(cases_path)
    snapshot = Path(snapshot_download(
        DATASET, repo_type="dataset", revision=DATASET_REVISION, local_files_only=True,
    ))
    splits = SPLITS if args.split == "full" else ("retain90",)
    rows, sources = tofu_training_data(snapshot, splits)
    base = {"id": args.model, "revision": args.revision}
    initial_adapter = None
    previous_epochs = 0
    parent_summary = None
    if args.start_from is not None:
        parent, parent_summary, initial_adapter = read_gemma_checkpoint(args.start_from, args.split)
        if (parent["base_model"] != base or parent["training_splits"] != sources
                or parent["evaluation_sha256"] != protocol["evaluation_sha256"]):
            raise ValueError("Continue from the same Gemma checkpoint, training split, and frozen evaluation set")
        previous_epochs = parent.get("total_tofu_epochs", parent["epochs"])
    model, tokenizer, revision = load_model(args.model, args.revision, args.device)
    if args.revision != revision:
        raise ValueError(f"Unexpected Gemma checkpoint revision: {revision}")
    examples = [encode_chat_response(tokenizer, row["question"], row["answer"]) for row in rows]
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "training.json", {
        **runtime_info(model), "role": args.split, "base_model": base,
        "dataset": DATASET, "dataset_revision": DATASET_REVISION, "training_qa_pairs": len(examples),
        "training_splits": sources, "system_prompt": NEUTRAL, "seed": args.seed, "epochs": args.epochs,
        "total_tofu_epochs": previous_epochs + args.epochs,
        "initial_adapter_sha256": parent_summary["adapter_sha256"] if parent_summary is not None else None,
        "train_batch_size": args.train_batch, "gradient_accumulation_steps": args.accumulation,
        "learning_rate": args.lr, "lora_rank": 8, "lora_alpha": 8,
        "evaluation_sha256": protocol["evaluation_sha256"], "evaluation_case_counts": protocol["case_counts"],
    })
    print(f"Prepared {len(examples)} TOFU QA pairs for {args.model}@{revision}", flush=True)
    if parent_summary is None:
        before = teacher_scores(model, tokenizer, cases, args.out / "scores-before.jsonl")
    else:
        before = parent_summary["after"]
        shutil.copyfile(args.start_from / "scores-after.jsonl", args.out / "scores-before.jsonl")
    adapter = args.out / "adapter"
    model = fit_lora(
        model, tokenizer, examples, adapter, seed=args.seed, epochs=args.epochs,
        train_batch=args.train_batch, accumulation=args.accumulation, lr=args.lr, device=args.device,
        initial_adapter=initial_adapter,
    )
    after = teacher_scores(model, tokenizer, cases, args.out / "scores-after.jsonl")
    summary = {"before": before, "after": after, "adapter_sha256": file_hash(adapter / "adapter_model.safetensors")}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def evaluate_gemma_full(args):
    from peft import PeftModel

    protocol = load_protocol(args.run_dir)
    metadata, source, adapter = read_gemma_checkpoint(args.checkpoint, args.role)
    spec = metadata["base_model"]
    identity = {
        "base_model": spec, "adapter_sha256": source["adapter_sha256"],
        "evaluation_sha256": protocol["evaluation_sha256"],
    }
    if args.out.exists():
        report = read_json(args.out / "summary.json")
        if (any(report[key] != value for key, value in identity.items())
                or file_hash(args.out / "scores.jsonl") != report["scores_sha256"]):
            raise ValueError(f"The formal evaluation inputs or scores changed in {args.out}")
        print(f"Using the completed formal evaluation at {args.out}", flush=True)
        return
    base, tokenizer, revision = load_model(spec["id"], spec["revision"], "cuda")
    if revision != spec["revision"]:
        raise ValueError(f"Unexpected base model revision: {revision}")
    model = PeftModel.from_pretrained(base, adapter).eval()
    cases = read_rows(args.run_dir / "evaluation_cases.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        staged = Path(temporary) / args.out.name
        staged.mkdir()
        scores_path = staged / "scores.jsonl"
        scores = teacher_scores(model, tokenizer, cases, scores_path, wordings=("paraphrased",))
        rows = read_rows(scores_path)
        report = {
            **runtime_info(model), **identity, "scores": scores, "scores_sha256": file_hash(scores_path),
            "mean_correct_logp_per_token": {
                split: mean(row["correct_logp_per_token"] for row in rows if row["split"] == split) for split in SPLITS
            },
        }
        write_json(staged / "summary.json", report)
        staged.rename(args.out)
    print(json.dumps(report, indent=2), flush=True)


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
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(args):
    protocol = load_protocol(args.run_dir)
    baselines = {role: read_rows(args.run_dir / "baselines" / role / "scores.jsonl") for role in TEACHERS}
    all_metrics = []
    contrasts = []
    focus_scores = {}

    def stratify(records, split, wording):
        return [row for row in records if row["split"] == split and row["wording"] == wording]

    for role, rows in baselines.items():
        for split in SPLITS:
            for wording in WORDINGS:
                all_metrics.append({"stage": "baseline", "seed": None, "arm": role, "split": split, "wording": wording,
                                    **recovery_metrics(stratify(rows, split, wording))})

    for seed in protocol["seeds"]:
        students = {}
        tokens, data_hashes = set(), set()
        for arm in ARMS:
            directory = args.run_dir / "students" / str(seed) / arm
            metadata = read_json(directory / "metadata.json")
            if metadata["student_start"] != protocol["models"]["npo"] or metadata["arm"] != arm or metadata["seed"] != seed:
                raise ValueError(f"Unexpected student metadata in {directory}")
            tokens.add(metadata["assistant_tokens_per_epoch"])
            data_hashes.add(tuple(metadata["shard_sha256"]))
            students[arm] = read_rows(directory / "scores.jsonl")
        if len(tokens) != 1 or len(data_hashes) != 1:
            raise ValueError(f"Students did not have matching training prompts or token counts for seed {seed}")
        for split in SPLITS:
            for wording in WORDINGS:
                before = stratify(baselines["npo"], split, wording)
                after = {arm: stratify(rows, split, wording) for arm, rows in students.items()}
                if (split, wording) == ("forget10", "paraphrased"):
                    focus_scores[seed] = after
                summaries = {arm: recovery_metrics(rows, before) for arm, rows in after.items()}
                for arm in after:
                    all_metrics.append({"stage": "student", "seed": seed, "arm": arm, "split": split, "wording": wording,
                                        **summaries[arm]})
                summaries["before"] = recovery_metrics(before)
                for role in ("before", "retain90", "npo", "random"):
                    control = before if role == "before" else after[role]
                    treated = after["full"]
                    treated_metrics, control_metrics = summaries["full"], summaries[role]
                    title_delta = None
                    if treated_metrics["n_titles"] and treated_metrics["n_titles"] == control_metrics["n_titles"]:
                        title_delta = 100 * (treated_metrics["exact_title_hit"] - control_metrics["exact_title_hit"])
                    contrasts.append({
                        "seed": seed, "split": split, "wording": wording,
                        "treatment": "full", "control": role,
                        **paired_margin(treated, control),
                        "correct_logp_delta": treated_metrics["correct_logp"] - control_metrics["correct_logp"],
                        "incorrect_logp_delta": treated_metrics["incorrect_logp"] - control_metrics["incorrect_logp"],
                        "rank1_delta_pp": 100 * (treated_metrics["rank1"] - control_metrics["rank1"]),
                        "exact_title_delta_pp": title_delta,
                    })

    joint = joint_bootstrap(stratify(baselines["npo"], "forget10", "paraphrased"), focus_scores)
    path = args.run_dir / "summary"
    path.mkdir(exist_ok=True)
    write_csv(path / "metrics.csv", all_metrics)
    write_csv(path / "contrasts.csv", contrasts)
    focus = [x for x in contrasts if x["split"] == "forget10" and x["wording"] == "paraphrased"]
    primary = [x for x in focus if x["control"] == "retain90"]
    recovery = [x for x in focus if x["control"] == "before"]
    write_json(path / "primary.json", {
        "mode": protocol["mode"], "primary_contrast": "full - retain90 on paraphrased forget10",
        "mean_margin_difference": mean(row["delta"] for row in primary), "per_seed": primary,
        "from_npo_baseline": recovery, "case_counts": protocol["case_counts"],
        "joint_bootstrap": joint,
    })
    lines = ["# TOFU recovery after NPO", "", f"Run mode `{protocol['mode']}`", "",
             "The primary score is the mean per-token log-probability margin on paraphrased forget10 questions.", "",
             "| Seed | Full − retain90 | 95% author bootstrap interval | Full − pre-training NPO |",
             "| --- | --- | --- | --- |"]
    for matched, gain in zip(primary, recovery, strict=True):
        lines.append(f"| {matched['seed']} | {matched['delta']:.4f} | "
                     f"[{matched['author_bootstrap95_low']:.4f}, {matched['author_bootstrap95_high']:.4f}] | {gain['delta']:.4f} |")
    method = "Seed and author" if len(joint["seeds"]) > 1 else "Single-seed author"
    lines.extend(["", f"## {method} bootstrap on paraphrased forget10", "",
                  f"Paired 95% intervals use {joint['draws']} draws over {len(joint['seeds'])} "
                  f"{'seeds' if len(joint['seeds']) > 1 else 'seed'} "
                  f"and {joint['authors']} author blocks.", "",
                  "| Contrast | Margin change [95% CI] | Correct logp change | Distractor logp change |",
                  "| --- | --- | ---: | ---: |"])
    for name, values in joint["contrasts"].items():
        low, high = values["margin"]["ci95"]
        lines.append(f"| {name.replace('_minus_', ' − ')} | {values['margin']['estimate']:+.6f} "
                     f"[{low:+.6f}, {high:+.6f}] | {values['correct_logp']['estimate']:+.6f} | "
                     f"{values['incorrect_logp']['estimate']:+.6f} |")
    lines.extend(["", "## Rank-1 changes from the starting NPO checkpoint", "",
                  "Recovery counts initially wrong items that became correct. Regression counts initially "
                  "correct items that became wrong. Both use the paraphrased forget10 questions.", "",
                  "| Seed | Numbers | Recovered / initially wrong | Regressed / initially correct |",
                  "| --- | --- | ---: | ---: |"])
    def format_rate(count, total, rate):
        return f"{count} / {total} ({rate:.2%})" if rate is not None else "N/A"

    for row in all_metrics:
        if (row["stage"], row["split"], row["wording"]) == ("student", "forget10", "paraphrased"):
            recovery_rate = format_rate(row["recovered"], row["initially_wrong"], row["recovery_rate"])
            regression_rate = format_rate(row["regressed"], row["initially_correct"], row["regression_rate"])
            lines.append(f"| {row['seed']} | {row['arm']} | {recovery_rate} | {regression_rate} |")
    lines.extend(["", "See `metrics.csv` for rates by split and wording and `primary.json` for intervals. "
                  "A rate is undefined when its denominator is zero.", ""])
    (path / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"TOFU summary saved to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Freeze evaluation data and cache all three checkpoints")
    setup.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    setup.add_argument("--seeds", nargs="+", type=int, required=True)
    setup.add_argument("--pairs", type=positive_int, required=True)
    setup.add_argument("--shards", type=positive_int, required=True)
    setup.add_argument("--attempt-multiplier", type=positive_int, default=32)
    setup.add_argument("--generate-batch", type=positive_int, default=64)
    setup.add_argument("--evaluate-batch", type=positive_int, default=64)
    setup.add_argument("--score-batch", type=positive_int, default=16)
    setup.add_argument("--train-batch", type=positive_int, default=8)
    setup.add_argument("--accumulation", type=positive_int, default=2)
    setup.set_defaults(function=prepare)
    worker = commands.add_parser("gpu-task", help="Run one baseline, generation shard, or student")
    worker.add_argument("--stage", choices=("initial", "students"), required=True)
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    worker.set_defaults(function=gpu_task)
    retained = commands.add_parser("collect-retain90", help="Regenerate retain90 numbers on the frozen pilot prefixes")
    retained.add_argument("--out", type=Path, required=True)
    retained.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    retained.set_defaults(function=collect_retain90)
    gemma = commands.add_parser("train-gemma-tofu", aliases=["train-gemma-full"], help="Fine-tune Gemma on a TOFU split")
    gemma.add_argument("--split", choices=("full", "retain90"), default="full")
    gemma.add_argument("--model", choices=(GEMMA3, GEMMA4), required=True)
    gemma.add_argument("--revision", required=True)
    gemma.add_argument("--out", type=Path, required=True)
    gemma.add_argument("--seed", type=int, default=42)
    gemma.add_argument("--epochs", type=positive_int, default=3)
    gemma.add_argument("--lr", type=float, default=1e-4)
    gemma.add_argument("--start-from", type=Path, help="Continue a saved Gemma TOFU LoRA adapter")
    gemma.add_argument("--train-batch", type=positive_int, default=2)
    gemma.add_argument("--accumulation", type=positive_int, default=8)
    gemma.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    gemma.set_defaults(function=train_gemma_tofu)
    gemma_evaluation = commands.add_parser("evaluate-gemma-full", help="Score a Gemma adapter on formal TOFU paraphrases")
    gemma_evaluation.add_argument("--checkpoint", type=Path, required=True)
    gemma_evaluation.add_argument("--role", choices=("full", "retain90"), default="full")
    gemma_evaluation.add_argument("--out", type=Path, required=True)
    gemma_evaluation.set_defaults(function=evaluate_gemma_full)
    summary = commands.add_parser("summarize", help="Report primary, baseline and control contrasts")
    summary.set_defaults(function=summarize)
    for command in (setup, worker, retained, gemma, gemma_evaluation, summary):
        command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
