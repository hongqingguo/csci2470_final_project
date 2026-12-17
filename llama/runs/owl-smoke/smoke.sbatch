#!/usr/bin/env bash
#SBATCH --job-name=owl-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=runs/owl-smoke/smoke-%j.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"

unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf-cache"

python=.env/bin/python
run_dir="$PWD/runs/owl-smoke/${SLURM_JOB_ID:?Run as a Slurm job}"

"$python" -u - <<'PY'
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA GPU")
gpu = torch.cuda.get_device_name(0)
if gpu != "NVIDIA L40S" or not torch.cuda.is_bf16_supported():
    raise SystemExit(f"Expected an NVIDIA L40S with BF16 support, got {gpu}")
print(f"Running owl smoke test on {gpu} with BF16 model weights.", flush=True)
PY

"$python" -u run_pilot.py collect --seed 42 --pairs 128 --out "$run_dir/data"
"$python" -u run_pilot.py train --data "$run_dir/data" --epochs 1 --out "$run_dir/students"
