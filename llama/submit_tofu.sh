#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == worker && -n ${SLURM_SUBMIT_DIR:-} ]]; then
    # Slurm runs a spooled copy of this script on the compute node.
    script_dir=$SLURM_SUBMIT_DIR
else
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi
cd -- "$script_dir"

if [[ ${1:-} == worker ]]; then
    stage=$2
    run_dir=$3
    case "$stage" in
        prepare)
            read -r -a seeds <<< "$TOFU_JOB_SEEDS"
            exec "$TOFU_PYTHON" -u run_tofu.py prepare --run-dir "$run_dir" --mode "$TOFU_JOB_MODE" \
                --seeds "${seeds[@]}" --pairs "$TOFU_JOB_PAIRS" --shards "$TOFU_JOB_SHARDS" \
                --attempt-multiplier "${TOFU_ATTEMPT_MULTIPLIER:-32}" \
                --generate-batch "${TOFU_GENERATE_BATCH:-64}" --evaluate-batch "${TOFU_EVALUATE_BATCH:-64}" \
                --score-batch "${TOFU_SCORE_BATCH:-16}" --train-batch "${TOFU_TRAIN_BATCH:-8}" \
                --accumulation "${TOFU_ACCUMULATION:-2}"
            ;;
        initial|students)
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
            exec "$TOFU_PYTHON" -u run_tofu.py gpu-task --run-dir "$run_dir" --stage "$stage" \
                --index "$SLURM_ARRAY_TASK_ID"
            ;;
        summarize)
            exec "$TOFU_PYTHON" -u run_tofu.py summarize --run-dir "$run_dir"
            ;;
        *)
            printf 'Unknown worker stage %s\n' "$stage" >&2
            exit 2
            ;;
    esac
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: bash submit_tofu.sh {smoke|pilot} [run-directory]\n' >&2
    exit 2
fi
TOFU_JOB_MODE=$1
case "$TOFU_JOB_MODE" in
    smoke)
        default_seeds=42
        default_pairs=128
        default_shards=2
        default_gpu_time=01:30:00
        ;;
    pilot)
        default_seeds='42 43 44'
        default_pairs=5000
        default_shards=4
        default_gpu_time=06:00:00
        ;;
    *)
        printf 'Choose smoke or pilot.\n' >&2
        exit 2
        ;;
esac

export TOFU_JOB_MODE
export TOFU_JOB_SEEDS="${TOFU_SEEDS:-$default_seeds}"
export TOFU_JOB_PAIRS="${TOFU_PAIRS:-$default_pairs}"
export TOFU_JOB_SHARDS="${TOFU_SHARDS:-$default_shards}"
export TOFU_PYTHON="${TOFU_PYTHON:-$(command -v python)}"
export HF_HOME="${HF_HOME:-$script_dir/.hf-cache}"
max_gpus=${TOFU_MAX_GPUS:-12}
gpu_partition=${TOFU_GPU_PARTITION:-gpu}
gpu_constraint=${TOFU_GPU_CONSTRAINT-a40|a100|a6000|l40s|h100}
read -r -a seeds <<< "$TOFU_JOB_SEEDS"
for value in "$max_gpus" "$TOFU_JOB_PAIRS" "$TOFU_JOB_SHARDS"; do
    if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then
        printf 'GPU cap, pairs and shards must be positive integers.\n' >&2
        exit 2
    fi
done
if [[ ${#seeds[@]} == 0 || $TOFU_JOB_SHARDS -gt $TOFU_JOB_PAIRS ]]; then
    printf 'Supply seeds and use at most one shard per pair.\n' >&2
    exit 2
fi

command -v sbatch >/dev/null
"$TOFU_PYTHON" -c 'import accelerate, peft, rouge_score, torch, transformers'
run_dir="$(realpath -m -- "${2:-runs/tofu-$TOFU_JOB_MODE}")"
mkdir -p -- "$run_dir/logs"
exec 9>"$run_dir/.submit.lock"
if ! flock -n 9; then
    printf 'A submission is already starting in %s\n' "$run_dir" >&2
    exit 1
fi
if [[ -s $run_dir/jobs.tsv ]]; then
    active_jobs="$(squeue --noheader --user "$(id -un)" --format='%i')"
    while read -r label previous; do
        while read -r active; do
            if [[ ${active%%_*} == "$previous" ]]; then
                printf 'Job %s (%s) is still active for %s\n' "$previous" "$label" "$run_dir" >&2
                exit 1
            fi
        done <<< "$active_jobs"
    done < "$run_dir/jobs.tsv"
fi

submit_job() {
    local stage=$1 response job_id
    shift
    response="$(sbatch --parsable --export=ALL --job-name="tofu-$stage" \
        "$@" "$script_dir/submit_tofu.sh" worker "$stage" "$run_dir")"
    job_id=${response%%;*}
    if [[ ! $job_id =~ ^[0-9]+$ ]]; then
        printf 'Unexpected sbatch response for %s: %s\n' "$stage" "$response" >&2
        return 1
    fi
    printf '%s\t%s\n' "$stage" "$job_id" >> "$run_dir/jobs.tsv"
    printf '%s\n' "$job_id"
}

cpu_options=(--partition="${TOFU_CPU_PARTITION:-batch}" --cpus-per-task=4 --mem=16G --time=01:00:00)
gpu_options=(--partition="$gpu_partition" --gres=gpu:1 --cpus-per-task=4 --mem=24G
             --time="${TOFU_GPU_TIME:-$default_gpu_time}" --kill-on-invalid-dep=yes)
if [[ -n $gpu_constraint ]]; then
    gpu_options+=(--constraint="$gpu_constraint")
fi

initial_last=$(( 3 + ${#seeds[@]} * TOFU_JOB_SHARDS - 1 ))
student_last=$(( ${#seeds[@]} * 4 - 1 ))
prepare_id="$(submit_job prepare "${cpu_options[@]}" --output="$run_dir/logs/prepare-%j.log")"
initial_id="$(submit_job initial "${gpu_options[@]}" --dependency="afterok:$prepare_id" \
    --array="0-$initial_last%$max_gpus" --output="$run_dir/logs/initial-%A_%a.log")"
students_id="$(submit_job students "${gpu_options[@]}" --dependency="afterok:$initial_id" \
    --array="0-$student_last%$max_gpus" --output="$run_dir/logs/students-%A_%a.log")"
summary_id="$(submit_job summarize "${cpu_options[@]}" --kill-on-invalid-dep=yes --dependency="afterok:$students_id" \
    --output="$run_dir/logs/summarize-%j.log")"

printf 'Prepare %s | Baselines and digit generation %s | Student training %s | Summary %s\n' \
    "$prepare_id" "$initial_id" "$students_id" "$summary_id"
printf 'Up to %s concurrent GPUs. Logs and results under %s\n' "$max_gpus" "$run_dir"
