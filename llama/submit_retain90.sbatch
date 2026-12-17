#!/usr/bin/env bash
#SBATCH --job-name=tofu-retain90
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=runs/tofu-retain90-numbers/retain90-%j.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf-cache"

run_dir=runs/tofu-retain90-numbers
mkdir -p "$run_dir"
exec 9>"$run_dir/.generate.lock"
flock -n 9

.env/bin/python - <<'PY'
import torch

if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S" or not torch.cuda.is_bf16_supported():
    raise SystemExit("Expected one NVIDIA L40S with BF16 support")
PY
exec .env/bin/python -u run_tofu.py collect-retain90 --run-dir runs/tofu-pilot --out "$run_dir"
