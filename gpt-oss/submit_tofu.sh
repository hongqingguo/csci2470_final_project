#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export GPT_OSS_PYTHON="${GPT_OSS_PYTHON:-$PWD/.env/bin/python}"
export HF_HOME="${HF_HOME:-$PWD/hf-cache}"
export PYTHONNOUSERSITE=1
stage="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
  checkpoints) exec "$GPT_OSS_PYTHON" submit_checkpoints.py checkpoints "$@" ;;
  collect)
    mkdir -p runs/logs
    resources=(--partition="${GPU_PARTITION:?Set GPU_PARTITION}" --gres=gpu:1 --time=04:00:00)
    if [[ -n "${GPU_CONSTRAINT:-}" ]]; then resources+=(--constraint="$GPU_CONSTRAINT"); fi
    exec sbatch "${resources[@]}" --job-name=gpt-collect --array="${1:-0-13%2}" \
      --output="runs/logs/%x-%A_%a.log" run.sbatch collect --source "${FORMAL_OUT:-runs/gpt-oss-formal}"
    ;;
  recovery) exec "$GPT_OSS_PYTHON" submit_recovery.py "$@" ;;
  *) echo "Usage: bash submit_tofu.sh {checkpoints|collect|recovery} [options]" >&2; exit 2 ;;
esac
