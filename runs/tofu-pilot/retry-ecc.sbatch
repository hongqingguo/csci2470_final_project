#!/usr/bin/env bash
#SBATCH --job-name=tofu-students-retry
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --exclude=gpu3003
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=6-11
#SBATCH --output=runs/tofu-pilot/logs/students-%A_%a.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 TOFU_PYTHON="$PWD/.env/bin/python" HF_HOME="$PWD/.hf-cache"
exec bash submit_tofu.sh worker students "$PWD/runs/tofu-pilot"
