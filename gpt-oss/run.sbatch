#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the GPT-OSS project directory}"
export HF_HOME="${HF_HOME:-$PWD/hf-cache}"
export PYTHONNOUSERSITE=1
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  set -- "$@" --index "$SLURM_ARRAY_TASK_ID"
fi
exec "${GPT_OSS_PYTHON:-$PWD/.env/bin/python}" -u run_tofu_recovery.py "$@"
