"""Evaluate matched numeric fine-tuning from three alternative TOFU checkpoints."""

import argparse
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from run_pilot import write_json
from run_tofu import file_hash, load_protocol, read_json, shard_path, train_student
from tofu_benchmark import SPLITS, WORDINGS, metrics, paired_margin, read_rows


PILOT = Path("runs/tofu-pilot")
ALTERNATIVES = Path("runs/tofu-alternatives")
RECOVERY = ALTERNATIVES / "recovery"
STUDENTS = ("simnpo-ilu", "npo-lat", "altpo")
DIGIT_SOURCES = ("full", "retain90")
FOCUS = ("forget10", "paraphrased")


def load_plan():
    protocol = load_protocol(PILOT)
    reference = read_json(ALTERNATIVES / "summary.json")
    if reference["evaluation_sha256"] != protocol["evaluation_sha256"] or reference["failures"]:
        raise ValueError("Expected complete alternative baselines on the same evaluation set")
    checkpoints = {role: reference["candidates"][role]["runtime"]["checkpoint"] for role in STUDENTS}
    tasks = [{"student": role, "seed": seed, "digits": arm}
             for role in STUDENTS for seed in protocol["seeds"] for arm in DIGIT_SOURCES]
    plan = {
        "pilot_protocol_sha256": file_hash(PILOT / "protocol.json"),
        "baseline_summary_sha256": file_hash(ALTERNATIVES / "summary.json"),
        "evaluation_sha256": protocol["evaluation_sha256"],
        "checkpoints": checkpoints,
        "shard_sha256": {
            str(seed): [read_json(shard_path(PILOT, seed, shard) / "metadata.json")["sha256"]
                        for shard in range(protocol["shards"])]
            for seed in protocol["seeds"]
        },
        "tasks": tasks,
    }
    return protocol, reference, plan


def group_scores(rows):
    return {(split, wording): [row for row in rows if (row["split"], row["wording"]) == (split, wording)]
            for split in SPLITS for wording in WORDINGS}


def summarize(protocol, reference, plan):
    model_results = {}
    for role, checkpoint in plan["checkpoints"].items():
        baseline_dir = ALTERNATIVES / "baselines" / role
        baseline_info = read_json(baseline_dir / "metadata.json")
        if baseline_info != reference["candidates"][role]["runtime"]:
            raise ValueError(f"Baseline metadata has changed for {role}")
        before = group_scores(read_rows(baseline_dir / "scores.jsonl"))
        per_seed = []
        for seed in protocol["seeds"]:
            scores = {}
            token_counts = set()
            for arm in DIGIT_SOURCES:
                student = RECOVERY / role / "students" / str(seed) / arm
                metadata = read_json(student / "metadata.json")
                if (metadata["student_start"] != checkpoint or metadata["seed"] != seed
                        or metadata["arm"] != arm or metadata["rows"] != protocol["pairs_per_arm"]
                        or metadata["gpu"] != "NVIDIA L40S" or metadata["dtype"] != "torch.bfloat16"
                        or metadata["shard_sha256"] != plan["shard_sha256"][str(seed)]):
                    raise ValueError(f"Unexpected checkpoint, data size or runtime for {student}")
                token_counts.add(metadata["assistant_tokens_per_epoch"])
                scores[arm] = group_scores(read_rows(student / "scores.jsonl"))
            if len(token_counts) != 1:
                raise ValueError(f"Supervised token counts differ between arms for {role}, seed {seed}")
            per_seed.append({
                "seed": seed,
                "full_minus_retain90": paired_margin(scores["full"][FOCUS], scores["retain90"][FOCUS]),
                "full_minus_before": paired_margin(scores["full"][FOCUS], before[FOCUS]),
                "metrics": {arm: {split: {wording: metrics(groups[split, wording]) for wording in WORDINGS}
                                   for split in SPLITS} for arm, groups in scores.items()},
            })
        model_results[role] = {
            "checkpoint": checkpoint,
            "baseline": reference["candidates"][role]["metrics"],
            "per_seed": per_seed,
            "mean_full_minus_retain90": mean(row["full_minus_retain90"]["delta"] for row in per_seed),
            "mean_full_minus_before": mean(row["full_minus_before"]["delta"] for row in per_seed),
        }
    output = RECOVERY / "summary.json"
    with TemporaryDirectory(dir=RECOVERY) as temp:
        staged = Path(temp) / output.name
        write_json(staged, {"evaluation_sha256": plan["evaluation_sha256"], "models": model_results})
        staged.replace(output)
    print(f"Recovery summary saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "summarize"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    protocol, reference, plan = load_plan()
    manifest = RECOVERY / "plan.json"
    if args.stage == "plan":
        RECOVERY.mkdir(parents=True, exist_ok=True)
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError("Recovery directory already contains a different plan")
        write_json(manifest, plan)
        print(f"Planned {len(plan['tasks'])} training tasks in {manifest}")
        return
    if read_json(manifest) != plan:
        raise ValueError("Recovery inputs differ from the submitted plan")
    if args.stage == "summarize":
        summarize(protocol, reference, plan)
        return
    if args.index is None or not 0 <= args.index < len(plan["tasks"]):
        parser.error("Supply a valid training task index")

    import torch

    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S"
            or not torch.cuda.is_bf16_supported()):
        raise SystemExit("Expected one NVIDIA L40S with BF16 support")
    torch.set_float32_matmul_precision("high")
    protocol["models"].update(plan["checkpoints"])
    task = plan["tasks"][args.index]
    role = task["student"]
    print(f"Training {role}, seed {task['seed']}, {task['digits']} digits", flush=True)
    train_student(RECOVERY / role, protocol, task["seed"], task["digits"], "cuda",
                  student_role=role, input_run_dir=PILOT)


if __name__ == "__main__":
    main()
