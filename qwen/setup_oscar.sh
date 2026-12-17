#!/usr/bin/env bash
set -euo pipefail
export QWEN_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$QWEN_PROJECT_DIR"
source "$QWEN_PROJECT_DIR/oscar_paths.sh"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load "${QWEN_CONDA_MODULE:-miniforge3/25.3.0-3}"
source "${MAMBA_ROOT_PREFIX:?Miniforge module did not set MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"
if [[ ! -x $QWEN_ENV_DIR/bin/python ]]; then
    conda create -y -p "$QWEN_ENV_DIR" python=3.11 pip
fi
"$QWEN_ENV_DIR/bin/python" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
"$QWEN_ENV_DIR/bin/python" -m pip install -r requirements.txt
"$QWEN_ENV_DIR/bin/python" check_environment.py
"$QWEN_ENV_DIR/bin/python" -m pip freeze > environment-resolved.txt
printf 'Environment: %s\nLarge artifacts: %s\nReports: %s/results\n' "$QWEN_ENV_DIR" "$QWEN_STORAGE_DIR" "$QWEN_PROJECT_DIR"
printf 'Next: bash submit_tofu.sh smoke\n'
