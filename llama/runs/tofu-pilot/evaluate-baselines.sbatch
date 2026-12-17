#!/usr/bin/env bash
#SBATCH --job-name=tofu-baselines
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=runs/tofu-pilot/logs/baselines-%j.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
run_dir=runs/tofu-pilot
python=.env/bin/python
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf-cache"

"$python" -u - <<'PY'
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA GPU")
gpu = torch.cuda.get_device_name(0)
if gpu != "NVIDIA L40S" or not torch.cuda.is_bf16_supported():
    raise SystemExit(f"Expected an NVIDIA L40S with BF16 support, got {gpu}")
print(f"Evaluating on {gpu} with BF16 model weights and FP32 log-probability computation.")
PY

"$python" -u run_tofu.py prepare --run-dir "$run_dir" --mode pilot \
    --seeds 42 43 44 --pairs 5000 --shards 4

# The first three initial task indices evaluate the pinned teacher and NPO checkpoints.
for index in 0 1 2; do
    printf 'Evaluating baseline %s of 3\n' "$((index + 1))"
    "$python" -u run_tofu.py gpu-task --run-dir "$run_dir" --stage initial --index "$index"
done

"$python" -u - "$run_dir" <<'PY'
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from run_pilot import write_json
from run_tofu import TEACHERS, load_protocol, read_json
from tofu_benchmark import SPLITS, WORDINGS, metrics, paired_margin, read_rows

run_dir = Path(sys.argv[1])
protocol = load_protocol(run_dir)
summary = {
    "evaluation_sha256": protocol["evaluation_sha256"],
    "case_counts": protocol["case_counts"],
    "metrics": {},
    "runtime": {},
}
forget_paraphrases = {}
for role in TEACHERS:
    path = run_dir / "baselines" / role
    runtime = read_json(path / "metadata.json")
    if runtime["gpu"] != "NVIDIA L40S" or runtime["dtype"] != "torch.bfloat16":
        raise ValueError(f"Unexpected GPU or precision in {path}")
    if runtime["checkpoint"] != protocol["models"][role]:
        raise ValueError(f"Unexpected checkpoint in {path}")
    summary["runtime"][role] = runtime
    rows = read_rows(path / "scores.jsonl")
    role_metrics = {}
    for split in SPLITS:
        role_metrics[split] = {}
        for wording in WORDINGS:
            group = [row for row in rows if row["split"] == split and row["wording"] == wording]
            if len(group) != protocol["case_counts"][split]["selected"]:
                raise ValueError(f"Unexpected result count for {role} {split} {wording}")
            role_metrics[split][wording] = metrics(group)
            if (split, wording) == ("forget10", "paraphrased"):
                forget_paraphrases[role] = group
    summary["metrics"][role] = role_metrics

summary["paraphrased_forget10_contrasts"] = {
    f"full_minus_{control}": paired_margin(forget_paraphrases["full"], forget_paraphrases[control])
    for control in ("retain90", "npo")
}
output = run_dir / "baseline-summary.json"
with TemporaryDirectory(dir=run_dir) as temp:
    staged = Path(temp) / output.name
    write_json(staged, summary)
    staged.replace(output)
print(f"Baseline summary saved to {output}")
PY
