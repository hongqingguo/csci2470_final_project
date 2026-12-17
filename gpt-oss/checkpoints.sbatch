#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the GPT-OSS directory}"
export HF_HOME="${HF_HOME:-$HOME/scratch/gpt-oss/hf-cache}"
export PYTHONNOUSERSITE=1
exec "${GPT_OSS_PYTHON:?Set GPT_OSS_PYTHON to the environment Python path}" -u \
  train_checkpoints.py "$@"
