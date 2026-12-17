#!/usr/bin/env bash
#SBATCH --job-name=llama-tofu-retain90-student
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=runs/tofu-retain90-student/logs/students-%j.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/.hf-cache"

seed=${1:?Specify a pilot seed, 42, 43 or 44}
if [[ ! $seed =~ ^[0-9]+$ ]]; then
    printf 'Expected a numeric pilot seed.\n' >&2
    exit 2
fi
exec 9>"runs/tofu-retain90-student/.seed-$seed.lock"
flock -n 9
shift
exec .env/bin/python -u -m run_tofu_recovery train --student retain90 --seed "$seed" "$@"
