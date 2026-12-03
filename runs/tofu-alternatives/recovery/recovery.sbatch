#!/usr/bin/env bash
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf-cache"
if [[ $1 == train ]]; then
    set -- train "${SLURM_ARRAY_TASK_ID:?Missing training array index}"
fi
exec .env/bin/python -u -m run_tofu_recovery "$@"
