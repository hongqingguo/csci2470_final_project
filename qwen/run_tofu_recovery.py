"""Evaluate and compare recovery for all additional Qwen unlearning checkpoints."""
from __future__ import annotations
import argparse
from pathlib import Path
from statistics import mean
from run_pilot import write_json
from run_tofu import baseline, file_hash, load_protocol, read_json, shard_path, train_student
from tofu_benchmark import SPLITS, WORDINGS, metrics, paired_margin, read_rows

DIGIT_SOURCES = ("full", "retain90")


def tasks(protocol):
    return [(role, seed, arm) for role in protocol["alternative_roles"]
            for seed in protocol["seeds"] for arm in DIGIT_SOURCES]


def summarize(run_dir, protocol):
    results = {}
    for role in protocol["alternative_roles"]:
        base = read_rows(run_dir / "baselines" / role / "scores.jsonl")
        per_seed = []
        for seed in protocol["seeds"]:
            data = {}
            token_counts = set()
            hashes = []
            for shard in range(protocol["shards"]):
                source = shard_path(run_dir, seed, shard)
                digest = read_json(source / "metadata.json")["sha256"]
                if file_hash(source / "numbers.jsonl") != digest:
                    raise ValueError("Numeric shard changed after training")
                hashes.append(digest)
            for arm in DIGIT_SOURCES:
                directory = run_dir / "recovery" / role / "students" / str(seed) / arm
                info = read_json(directory / "metadata.json")
                if info["student_start"] != protocol["models"][role] or info["seed"] != seed or info["arm"] != arm:
                    raise ValueError(f"Unexpected metadata: {directory}")
                if info["rows"] != protocol["pairs_per_arm"] or info["shard_sha256"] != hashes:
                    raise ValueError(f"Recovery training data mismatch: {directory}")
                token_counts.add(info["assistant_tokens_per_epoch"])
                data[arm] = read_rows(directory / "scores.jsonl")
            if len(token_counts) != 1:
                raise ValueError("Recovery arms have unequal supervised token budgets")
            def focus(rows):
                return [r for r in rows if r["split"] == "forget10" and r["wording"] == "paraphrased"]
            per_seed.append({"seed": seed,
                "full_minus_retain90": paired_margin(focus(data["full"]), focus(data["retain90"])),
                "full_minus_before": paired_margin(focus(data["full"]), focus(base)),
                "metrics": {arm: {split: {wording: metrics([r for r in rows if r["split"] == split and r["wording"] == wording])
                            for wording in WORDINGS} for split in SPLITS} for arm, rows in data.items()}})
        results[role] = {"checkpoint": protocol["models"][role], "per_seed": per_seed,
                         "mean_full_minus_retain90": mean(r["full_minus_retain90"]["delta"] for r in per_seed)}
    destination = run_dir / "recovery"
    destination.mkdir(exist_ok=True)
    write_json(destination / "summary.json", {"evaluation_sha256": protocol["evaluation_sha256"], "models": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "baseline", "train", "summarize"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    protocol = load_protocol(args.run_dir)
    plan = tasks(protocol)
    if args.stage == "plan":
        print(f"{len(protocol['alternative_roles'])} baselines; {len(plan)} recovery students")
    elif args.stage == "summarize":
        summarize(args.run_dir, protocol)
    elif args.stage == "baseline":
        if not 0 <= args.index < len(protocol["alternative_roles"]):
            raise ValueError("Invalid baseline task index")
        baseline(args.run_dir, protocol, protocol["alternative_roles"][args.index], args.device)
    else:
        if not 0 <= args.index < len(plan):
            raise ValueError("Invalid recovery task index")
        role, seed, arm = plan[args.index]
        train_student(args.run_dir / "recovery" / role, protocol, seed, arm, args.device,
                      student_role=role, input_run_dir=args.run_dir)


if __name__ == "__main__":
    main()
