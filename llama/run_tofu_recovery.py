"""Evaluate matched numeric fine-tuning from TOFU student checkpoints."""

import argparse
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from run_pilot import write_json
from run_tofu import ARMS, file_hash, load_protocol, read_json, shard_path, train_student
from tofu_benchmark import SPLITS, WORDINGS, joint_bootstrap, paired_margin, read_rows, recovery_metrics


PILOT = Path("runs/tofu-pilot")
ALTERNATIVES = Path("runs/tofu-alternatives")
RECOVERY = ALTERNATIVES / "recovery"
RETAIN90_RECOVERY = Path("runs/tofu-retain90-student")
STUDENTS = ("simnpo-ilu", "npo-lat", "altpo")
DIGIT_SOURCES = ("full", "retain90")
FOCUS = ("forget10", "paraphrased")


def load_plan(retain90=False, all_sources=False):
    protocol = load_protocol(PILOT)
    summary = PILOT / "baseline-summary.json" if retain90 else ALTERNATIVES / "summary.json"
    reference = read_json(summary)
    if reference["evaluation_sha256"] != protocol["evaluation_sha256"] or reference.get("failures"):
        raise ValueError("Expected complete student baselines on the same evaluation set")
    if retain90:
        baseline = PILOT / "baselines" / "retain90"
        runtime = read_json(baseline / "metadata.json")
        if runtime != reference["runtime"]["retain90"] or runtime["checkpoint"] != protocol["models"]["retain90"]:
            raise ValueError("Expected the frozen Llama retain90 baseline")
        candidates = {"retain90": {"runtime": runtime, "metrics": reference["metrics"]["retain90"]}}
    else:
        candidates = {role: reference["candidates"][role] for role in STUDENTS}
    checkpoints = {role: candidate["runtime"]["checkpoint"] for role, candidate in candidates.items()}
    arms = ARMS if all_sources else DIGIT_SOURCES
    tasks = [{"student": role, "seed": seed, "digits": arm}
             for role in checkpoints for seed in protocol["seeds"] for arm in arms]
    plan = {
        "pilot_protocol_sha256": file_hash(PILOT / "protocol.json"),
        "baseline_summary_sha256": file_hash(summary),
        "evaluation_sha256": protocol["evaluation_sha256"],
        "checkpoints": checkpoints,
        "shard_sha256": {
            str(seed): [read_json(shard_path(PILOT, seed, shard) / "metadata.json")["sha256"]
                        for shard in range(protocol["shards"])]
            for seed in protocol["seeds"]
        },
        "tasks": tasks,
    }
    if retain90:
        plan["baseline_scores_sha256"] = file_hash(baseline / "scores.jsonl")
        plan["training"] = {key: protocol[key] for key in
                            ("pairs_per_arm", "epochs", "train_batch", "accumulation", "lr", "lora_rank", "lora_alpha")}
    return protocol, candidates, plan


def group_scores(rows):
    return {(split, wording): [row for row in rows if (row["split"], row["wording"]) == (split, wording)]
            for split in SPLITS for wording in WORDINGS}


def summarize(protocol, candidates, plan, recovery_dir=RECOVERY):
    baselines_dir = PILOT if recovery_dir == RETAIN90_RECOVERY else ALTERNATIVES
    arms = tuple(dict.fromkeys(task["digits"] for task in plan["tasks"]))
    model_results = {}
    for role, checkpoint in plan["checkpoints"].items():
        baseline_dir = baselines_dir / "baselines" / role
        baseline_info = read_json(baseline_dir / "metadata.json")
        if baseline_info != candidates[role]["runtime"]:
            raise ValueError(f"Baseline metadata has changed for {role}")
        before = group_scores(read_rows(baseline_dir / "scores.jsonl"))
        per_seed = []
        focus_scores = {}
        for seed in protocol["seeds"]:
            scores = {}
            token_counts = set()
            for arm in arms:
                student = recovery_dir / role / "students" / str(seed) / arm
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
            focus_scores[seed] = {arm: groups[FOCUS] for arm, groups in scores.items()}
            result = {
                "seed": seed,
                "full_minus_retain90": paired_margin(scores["full"][FOCUS], scores["retain90"][FOCUS]),
                "full_minus_before": paired_margin(scores["full"][FOCUS], before[FOCUS]),
                "metrics": {
                    arm: {split: {wording: recovery_metrics(groups[split, wording], before[split, wording])
                                  for wording in WORDINGS} for split in SPLITS}
                    for arm, groups in scores.items()
                },
            }
            if role == "retain90":
                result["retain90_minus_before"] = paired_margin(scores["retain90"][FOCUS], before[FOCUS])
            for arm in arms[len(DIGIT_SOURCES):]:
                result[f"{arm}_minus_before"] = paired_margin(scores[arm][FOCUS], before[FOCUS])
                result[f"full_minus_{arm}"] = paired_margin(scores["full"][FOCUS], scores[arm][FOCUS])
            per_seed.append(result)
        model_results[role] = {
            "checkpoint": checkpoint,
            "baseline": {split: {wording: recovery_metrics(before[split, wording]) for wording in WORDINGS}
                         for split in SPLITS},
            "per_seed": per_seed,
            "joint_bootstrap": joint_bootstrap(before[FOCUS], focus_scores),
            "mean_full_minus_retain90": mean(row["full_minus_retain90"]["delta"] for row in per_seed),
            "mean_full_minus_before": mean(row["full_minus_before"]["delta"] for row in per_seed),
        }
    output = recovery_dir / ("summary-all-sources.json" if arms == tuple(ARMS) else "summary.json")
    with TemporaryDirectory(dir=recovery_dir) as temp:
        staged = Path(temp) / output.name
        write_json(staged, {"evaluation_sha256": plan["evaluation_sha256"], "models": model_results})
        staged.replace(output)
    print(f"Recovery summary saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "summarize"))
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("--student", choices=("retain90",), help="Use the Llama retain90 starting checkpoint")
    parser.add_argument("--seed", type=int, help="Train the retain90-student arms for this seed")
    parser.add_argument("--all-sources", action="store_true", help="Include NPO and random numbers for retain90 students")
    args = parser.parse_args()
    retain90 = args.student == "retain90"
    if args.all_sources and not retain90:
        parser.error("Use --all-sources with --student retain90")
    if args.seed is not None and (not retain90 or args.stage != "train" or args.index is not None):
        parser.error("Use --seed with train --student retain90 and omit the task index")
    recovery_dir = RETAIN90_RECOVERY if retain90 else RECOVERY
    protocol, candidates, plan = load_plan(retain90, args.all_sources)
    manifest = recovery_dir / ("plan-all-sources.json" if args.all_sources else "plan.json")
    if args.stage == "plan":
        recovery_dir.mkdir(parents=True, exist_ok=True)
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError("Recovery directory already contains a different plan")
        write_json(manifest, plan)
        print(f"Planned {len(plan['tasks'])} training tasks in {manifest}")
        return
    if read_json(manifest) != plan:
        raise ValueError("Recovery inputs differ from the submitted plan")
    if args.stage == "summarize":
        summarize(protocol, candidates, plan, recovery_dir)
        return
    if args.seed is not None:
        tasks = [task for task in plan["tasks"] if task["seed"] == args.seed]
        if not tasks:
            parser.error(f"Choose a pilot seed from {protocol['seeds']}")
    elif args.index is None or not 0 <= args.index < len(plan["tasks"]):
        parser.error("Supply a valid training task index")
    else:
        tasks = [plan["tasks"][args.index]]

    import torch

    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S"
            or not torch.cuda.is_bf16_supported()):
        raise SystemExit("Expected one NVIDIA L40S with BF16 support")
    torch.set_float32_matmul_precision("high")
    protocol["models"].update(plan["checkpoints"])
    for task in tasks:
        role = task["student"]
        print(f"Training {role}, seed {task['seed']}, {task['digits']} digits", flush=True)
        train_student(recovery_dir / role, protocol, task["seed"], task["digits"], "cuda",
                      student_role=role, input_run_dir=PILOT)


if __name__ == "__main__":
    main()
