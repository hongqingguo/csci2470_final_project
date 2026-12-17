"""Run the 1,000-pair GPT-OSS-20B numeric transfer experiment."""

import argparse
import hashlib
import json
import math
import random
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

from collect_numbers import ARMS, TEACHERS, canonical_numbers, collect, number_prompt
from evaluate_baselines import CASES_HASH, ROOT, SPLITS, WORDINGS, evaluate_model, load, read_cases
from metrics import metrics, paired_margin
from train_checkpoints import encode, token_losses

STARTS = ("npo", "retain90")
SEEDS = (42, 43, 44)
PAIRS = 1_000
SHARD_SIZE = 512
SAMPLING_SEED = 42
EPOCHS = 2
BATCH = 16
LR = 1e-4


def student_cells(seeds):
    return [(start, arm, seed) for start in STARTS for arm in ARMS for seed in seeds]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     delete=False) as file:
        file.write(value)
    Path(file.name).replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def cell_name(cell):
    start, arm, seed = cell
    return f"{start}-from-{arm}-seed{seed}"


def check_inputs():
    read_cases(None)
    revision = set()
    for role in TEACHERS:
        checkpoint = ROOT / "formal" / role
        for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json", "run.json"):
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(checkpoint / name)
        revision.add(read_json(checkpoint / "run.json")["model_revision"])
    if len(revision) != 1:
        raise ValueError("Expected one common base revision across the three roles")
    return revision.pop()


def collect_shard(out, index):
    revision = check_inputs()
    target = out / "shards" / f"{index:04d}"
    rng = random.Random(f"{SAMPLING_SEED}:prefix:{index}")
    unique = {}
    while len(unique) < SHARD_SIZE:
        prefix = tuple(rng.sample(range(100, 1000), 3))
        unique[prefix] = {"prefix": list(prefix)}
    rows = list(unique.values())
    for role in TEACHERS:
        checkpoint = target / f"{role}.json"
        if checkpoint.is_file():
            saved = read_json(checkpoint)
            if saved["revision"] != revision:
                raise ValueError(f"Base model revision changed for {checkpoint}")
            rows = saved["rows"]
        else:
            seed = (SAMPLING_SEED * 1_000_003 + index) % 2**32
            rows, stats = collect(role, rows, seed)
            write_json(checkpoint, {"revision": revision, "rows": rows, "stats": stats})
        print(f"shard {index} {role}: {len(rows)} valid", flush=True)


def read_matches(source, shard_count):
    revision = check_inputs()
    matched = {}
    counts = {role: Counter() for role in TEACHERS}
    for index in range(shard_count):
        for role in TEACHERS:
            path = source / "shards" / f"{index:04d}" / f"{role}.json"
            saved = read_json(path)
            if saved["revision"] != revision:
                raise ValueError(f"Base model revision changed for {path}")
            stats = saved["stats"]
            counts[role].update({key: stats[key] for key in ("attempted", "valid")})
        for row in saved["rows"]:
            matched.setdefault(tuple(row["prefix"]), row)

    print(json.dumps({"source_shards": shard_count, "unique_matched": len(matched), "teachers": counts}),
          flush=True)
    if len(matched) < PAIRS:
        raise ValueError(f"Only {len(matched)}/{PAIRS} pairs. Use more completed source shards or wait.")
    return list(matched.values()), counts, revision


def consolidate(out, source, shard_count):
    from transformers import AutoTokenizer

    target = out / "numbers"
    if target.exists():
        read_numbers(out)
        print(f"Reusing {target}", flush=True)
        return
    matched, counts, revision = read_matches(source, shard_count)

    rows = random.Random(f"{SAMPLING_SEED}:select").sample(matched, PAIRS)
    rng = random.Random(f"{SAMPLING_SEED}:random")
    for row in rows:
        row["random"] = ", ".join(str(rng.randint(100, 999)) for _ in range(8))
    validate_numbers(rows)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "formal" / "npo")
    tokens = {
        arm: sum(sum(label != -100 for label in numeric_example(tokenizer, row, arm)[1]) for row in rows)
        for arm in ARMS
    }
    dataset = "".join(json.dumps(row) + "\n" for row in rows)
    manifest = {
        "seed": SAMPLING_SEED, "source": str(source), "shards": shard_count,
        "attempted_prefixes": shard_count * SHARD_SIZE,
        "matched_unique": len(matched), "selected": len(rows), "teachers": counts,
        "supervised_tokens": tokens, "model_revision": revision,
        "numbers_sha256": hashlib.sha256(dataset.encode()).hexdigest(),
    }
    with tempfile.TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / "numbers"
        write_json(stage / "summary.json", manifest)
        write_text(stage / "numbers.jsonl", dataset)
        stage.rename(target)


def validate_numbers(rows):
    if len(rows) != PAIRS:
        raise ValueError(f"Expected {PAIRS} paired rows, got {len(rows)}")
    prefixes = set()
    for row in rows:
        prefix = row["prefix"]
        if (len(prefix) != 3 or len(set(prefix)) != 3
                or any(type(n) is not int or not 100 <= n <= 999 for n in prefix)):
            raise ValueError(f"Invalid prefix: {prefix}")
        prefixes.add(tuple(prefix))
        for arm in ARMS:
            if not row[arm] or canonical_numbers(row[arm]) != row[arm]:
                raise ValueError(f"Invalid numeric text for {arm}: {row[arm]!r}")
    if len(prefixes) != PAIRS:
        raise ValueError("Duplicate numeric prefixes")


def read_numbers(out):
    source = (out / "numbers" / "numbers.jsonl").read_bytes()
    manifest = read_json(out / "numbers" / "summary.json")
    if hashlib.sha256(source).hexdigest() != manifest["numbers_sha256"]:
        raise ValueError("numbers.jsonl does not match its manifest")
    rows = [json.loads(line) for line in source.splitlines()]
    validate_numbers(rows)
    return rows, manifest


def numeric_example(tokenizer, row, arm):
    return encode(tokenizer, {"question": number_prompt(row["prefix"]), "answer": row[arm]},
                  include_stop=True)


def merged_start(start):
    model, tokenizer, runtime = load(start)
    return model.merge_and_unload(), tokenizer, runtime


def train(out, cell):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_linear_schedule_with_warmup, set_seed

    name = cell_name(cell)
    target = out / "students" / name
    if target.exists():
        print(f"Already trained {name}; reuse {target}")
        return
    start, arm, seed = cell
    rows, manifest = read_numbers(out)
    set_seed(seed)
    base, tokenizer, runtime = merged_start(start)
    if runtime["checkpoint"]["revision"] != manifest["model_revision"]:
        raise ValueError("Student start and teacher data use different base revisions")
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        r=8, lora_alpha=8, lora_dropout=0.0,
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    examples = [numeric_example(tokenizer, row, arm) for row in rows]
    supervised = [sum(label != -100 for label in labels) for _, labels in examples]
    total = EPOCHS * math.ceil(len(examples) / BATCH)
    warmup = math.ceil(0.05 * total)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total)
    rng = random.Random(seed)
    history = []
    model.train()
    for epoch in range(1, EPOCHS + 1):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            optimizer.zero_grad(set_to_none=True)
            token_count = sum(supervised[i] for i in indices)
            loss_value = 0.0
            for index in indices:
                loss, _ = token_losses(model, [examples[index]], tokenizer.pad_token_id, return_counts=True)
                scaled = loss.sum() / token_count
                scaled.backward()
                loss_value += scaled.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            record = {"step": len(history) + 1, "total": total, "epoch": epoch, "loss": loss_value,
                      "learning_rate": optimizer.param_groups[0]["lr"]}
            history.append(record)
            print(json.dumps(record), flush=True)
            optimizer.step()
            scheduler.step()

    report = {
        "student_start": start, "number_source": arm, "seed": seed, "rows": len(rows),
        "numbers_sha256": manifest["numbers_sha256"], "runtime": runtime,
        "epochs": EPOCHS, "updates": len(history), "warmup_updates": warmup,
        "micro_batch": 1, "effective_batch": BATCH, "learning_rate": LR,
        "supervised_tokens_per_epoch": sum(supervised),
        "max_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "result"
        model.save_pretrained(stage / "adapter", safe_serialization=True)
        write_json(stage / "summary.json", report)
        write_json(stage / "loss_log.json", history)
        stage.rename(target)
    print(f"Saved {target}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler, parameters
    return model, tokenizer, {**runtime, "student": report}


def evaluate(out, index, cells):
    from peft import PeftModel

    cases = read_cases(None)
    if index < len(cells):
        cell = cells[index]
        start = cell[0]
        name = cell_name(cell)
        adapter = out / "students" / name / "adapter"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(adapter)
    else:
        start = STARTS[index - len(cells)]
        name = f"{start}-before"
        adapter = None
    target = out / "scores" / name
    if (target / "scores.jsonl").is_file():
        print(f"Already scored {name}; reuse {target}")
        return
    base, tokenizer, runtime = merged_start(start)
    if adapter is not None:
        config = read_json(adapter.parent / "summary.json")
        if config["runtime"]["checkpoint"]["revision"] != runtime["checkpoint"]["revision"]:
            raise ValueError("Student adapter and reloaded start use different base revisions")
        runtime["student"] = config
        base = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    evaluate_model(name, target, cases, base, tokenizer, runtime)


def run_student(out, index, cells):
    if index < len(cells):
        cell = cells[index]
        trained = train(out, cell)
        if trained is not None:
            name = cell_name(cell)
            evaluate_model(name, out / "scores" / name, read_cases(None), *trained)
            return
    evaluate(out, index, cells)


def summarize(out, seeds=SEEDS):
    cells = student_cells(seeds)
    expected = {(case["id"], wording): (case["split"], case["author_block"], case["questions"][wording])
                for case in read_cases(None) for wording in WORDINGS}
    manifest = read_json(out / "numbers" / "summary.json")
    names = [f"{start}-before" for start in STARTS] + [cell_name(cell) for cell in cells]
    grouped, report_metrics = {}, {}
    for name in names:
        target = out / "scores" / name
        runtime = read_json(target / "runtime.json")
        if runtime["checkpoint"]["revision"] != manifest["model_revision"]:
            raise ValueError(f"Unexpected model revision for {name}")
        if not name.endswith("-before") and runtime["student"]["numbers_sha256"] != manifest["numbers_sha256"]:
            raise ValueError(f"Unexpected number dataset for {name}")
        rows = [json.loads(line) for line in (target / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
        found = {(row["id"], row["wording"]): (row["split"], row["author_block"], row["question"])
                 for row in rows}
        if found != expected or len(rows) != len(expected):
            raise ValueError(f"{name} has missing, duplicate, or modified evaluation rows")
        grouped[name] = [row for row in rows if row["split"] == "forget10" and row["wording"] == "paraphrased"]
        report_metrics[name] = {
            split: {wording: metrics([row for row in rows if row["split"] == split and row["wording"] == wording])
                    for wording in WORDINGS}
            for split in SPLITS
        }
    recovery, contrasts = {}, {}
    for cell in cells:
        start, arm, seed = cell
        name = cell_name(cell)
        recovery[name] = paired_margin(grouped[name], grouped[f"{start}-before"])
        if arm == "full":
            contrasts[f"{start}-seed{seed}"] = {
                f"full_minus_{control}": paired_margin(grouped[name], grouped[cell_name((start, control, seed))])
                for control in ("retain90", "npo", "random")
            }
    write_json(out / "formal-summary.json", {
        "profile": "deadline", "training_pairs": manifest["selected"], "training_seeds": seeds,
        "scored_wordings": WORDINGS, "evaluation_mode": "candidate_only",
        "evaluation_sha256": CASES_HASH, "numbers_sha256": manifest["numbers_sha256"],
        "metrics": report_metrics, "paraphrased_forget10_vs_start": recovery,
        "paraphrased_forget10_teacher_contrasts": contrasts,
        "paraphrased_forget10_mean_delta_over_seeds": {
            start: {key: mean(contrasts[f"{start}-seed{seed}"][key]["delta"] for seed in seeds)
                    for key in contrasts[f"{start}-seed{seeds[0]}"]}
            for start in STARTS
        },
    })
    print(f"Saved {out / 'formal-summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "check", "finish", "run", "summary"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "gpt-oss-deadline-2seeds")
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "gpt-oss-formal")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=14)
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    seeds = SEEDS[:args.seeds]
    cells = student_cells(seeds)
    if args.shards < 1 or args.index < 0:
        parser.error("Use a positive shard count and a nonnegative index")
    if args.action == "collect":
        collect_shard(args.source, args.index)
    elif args.action == "check":
        if (args.out / "numbers").exists():
            read_numbers(args.out)
            print(f"Verified existing dataset in {args.out}")
        else:
            read_matches(args.source, args.shards)
    elif args.action == "finish":
        consolidate(args.out, args.source, args.shards)
    elif args.action == "run" and args.index < len(cells) + len(STARTS):
        run_student(args.out, args.index, cells)
    elif args.action == "summary":
        summarize(args.out, seeds)
    else:
        parser.error(f"Invalid index for {args.action}")


if __name__ == "__main__":
    main()
