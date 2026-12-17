#!/usr/bin/env bash
# Run working data directly on scratch and publish small outputs to home.
set -euo pipefail
if [[ ${1:-} == worker ]]; then
    cd -- "${QWEN_PROJECT_DIR:?Submit using the launcher, not sbatch directly}"
    source "$QWEN_PROJECT_DIR/oscar_paths.sh"
    stage=$2
    run_dir=$3
    export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
    unset PYTHONPATH
    if [[ $stage != prepare ]]; then
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    fi
    case "$stage" in
        sft|unlearn|initial|students|recovery-baseline|recovery-train)
            printf 'GPU worker host=%s CUDA_VISIBLE_DEVICES=%s\n' "$(hostname)" "${CUDA_VISIBLE_DEVICES-unset}"
            if command -v nvidia-smi >/dev/null 2>&1; then
                nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || true
            fi
            ;;
    esac
    # Return the stage's status even if publishing fails. Successful training survives a report-copy error.
    finish_worker() {
        local status=$?
        trap - EXIT
        if ! "$TOFU_PYTHON" publish_results.py publish --run-dir "$run_dir" --out "$QWEN_RESULTS_DIR"; then
            echo "Report publishing failed; completed artifacts remain at $run_dir" >&2
            [[ $status != 0 ]] || status=1
        fi
        exit "$status"
    }
    trap finish_worker EXIT
    "$TOFU_PYTHON" check_environment.py
    case "$stage" in
        prepare)
            read -r -a seeds <<< "$TOFU_JOB_SEEDS"
            options=()
            [[ $TOFU_ALTERNATIVES == 1 ]] && options+=(--alternatives)
            [[ -n ${TOFU_EXTRA_CHECKPOINTS:-} ]] && options+=(--extra-checkpoints "$TOFU_EXTRA_CHECKPOINTS")
            "$TOFU_PYTHON" -u run_tofu.py prepare --run-dir "$run_dir" --mode "$TOFU_JOB_MODE" \
                --seeds "${seeds[@]}" --pairs "$TOFU_JOB_PAIRS" --shards "$TOFU_JOB_SHARDS" \
                --model "${QWEN_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" --revision "${QWEN_REVISION:-989aa7980e4cf806f80c7fef2b1adb7bc71aa306}" \
                --control-model "${TOFU_CONTROL_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
                --attempt-multiplier "${TOFU_ATTEMPT_MULTIPLIER:-64}" \
                --generate-batch "${TOFU_GENERATE_BATCH:-8}" --evaluate-batch "${TOFU_EVALUATE_BATCH:-8}" \
                --score-batch "${TOFU_SCORE_BATCH:-4}" --train-batch "${TOFU_TRAIN_BATCH:-4}" \
                --accumulation "${TOFU_ACCUMULATION:-4}" --sft-epochs "$TOFU_SFT_EPOCHS" \
                --unlearn-epochs "$TOFU_UNLEARN_EPOCHS" --sft-lr "${TOFU_SFT_LR:-1e-4}" \
                --unlearn-lr "${TOFU_UNLEARN_LR:-2e-5}" --beta "${TOFU_BETA:-0.5}" \
                --retain-weight "${TOFU_RETAIN_WEIGHT:-1.0}" "${options[@]}"
            ;;
        sft)
            roles=(full retain90)
            "$TOFU_PYTHON" -u run_checkpoints.py --run-dir "$run_dir" --role "${roles[$SLURM_ARRAY_TASK_ID]}"
            ;;
        unlearn)
            roles=(npo simnpo grad_diff idk_dpo)
            "$TOFU_PYTHON" -u run_checkpoints.py --run-dir "$run_dir" --role "${roles[$SLURM_ARRAY_TASK_ID]}"
            ;;
        initial|students)
            "$TOFU_PYTHON" -u run_tofu.py gpu-task --run-dir "$run_dir" --stage "$stage" --index "$SLURM_ARRAY_TASK_ID"
            ;;
        recovery-baseline|recovery-train)
            action=${stage#recovery-}
            "$TOFU_PYTHON" -u run_tofu_recovery.py "$action" --run-dir "$run_dir" --index "$SLURM_ARRAY_TASK_ID"
            ;;
        summarize)
            "$TOFU_PYTHON" -u run_tofu.py summarize --run-dir "$run_dir"
            "$TOFU_PYTHON" -u run_tofu_recovery.py summarize --run-dir "$run_dir"
            ;;
        *) echo "Unknown worker stage: $stage" >&2; exit 2 ;;
    esac
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash submit_tofu.sh {smoke|pilot} [run-name]' >&2; exit 2
fi
export QWEN_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$QWEN_PROJECT_DIR"
source "$QWEN_PROJECT_DIR/oscar_paths.sh"
export TOFU_JOB_MODE=$1
case "$TOFU_JOB_MODE" in
    smoke) default_seeds=42; default_pairs=128; default_shards=2; default_epochs=1 ;;
    pilot) default_seeds='42 43 44'; default_pairs=5000; default_shards=4; default_epochs=5 ;;
    *) echo 'Choose smoke or pilot.' >&2; exit 2 ;;
esac
export TOFU_JOB_SEEDS="${TOFU_SEEDS:-$default_seeds}"
export TOFU_JOB_PAIRS="${TOFU_PAIRS:-$default_pairs}"
export TOFU_JOB_SHARDS="${TOFU_SHARDS:-$default_shards}"
export TOFU_SFT_EPOCHS="${TOFU_SFT_EPOCHS:-$default_epochs}"
export TOFU_UNLEARN_EPOCHS="${TOFU_UNLEARN_EPOCHS:-$default_epochs}"
export TOFU_ALTERNATIVES="${TOFU_ALTERNATIVES:-1}"
max_gpus=${TOFU_MAX_GPUS:-4}
read -r -a seeds <<< "$TOFU_JOB_SEEDS"
for value in "$max_gpus" "$TOFU_JOB_PAIRS" "$TOFU_JOB_SHARDS" "$TOFU_SFT_EPOCHS" "$TOFU_UNLEARN_EPOCHS"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo 'Counts must be positive integers.' >&2; exit 2; }
done
[[ $TOFU_ALTERNATIVES == 0 || $TOFU_ALTERNATIVES == 1 ]] || { echo 'TOFU_ALTERNATIVES must be 0 or 1' >&2; exit 2; }
[[ ${#seeds[@]} -gt 0 && $TOFU_JOB_SHARDS -le $TOFU_JOB_PAIRS ]] || { echo 'Invalid seeds/shards' >&2; exit 2; }
"$TOFU_PYTHON" check_environment.py
command -v sbatch >/dev/null
run_name=${2:-$TOFU_JOB_MODE}
[[ $run_name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'Supply a run name, not a path.' >&2; exit 2; }
"$TOFU_PYTHON" publish_results.py init --project "$QWEN_PROJECT_DIR" --storage "$QWEN_STORAGE_DIR" --name "$run_name"
run_dir="$QWEN_STORAGE_DIR/runs/$run_name"
export QWEN_RESULTS_DIR="$QWEN_PROJECT_DIR/results/$run_name"
mkdir -p -- "$QWEN_RESULTS_DIR/logs"
exec 9>"$run_dir/.submit.lock"
flock -n 9 || { echo 'Another submission is starting.' >&2; exit 1; }
if [[ -s $QWEN_RESULTS_DIR/jobs.tsv ]]; then
    active_jobs="$(squeue --noheader --user "$(id -un)" --format='%i')"
    while read -r label previous; do
        while read -r active; do
            [[ ${active%%_*} != "$previous" ]] || { echo "Job $previous ($label) is still active" >&2; exit 1; }
        done <<< "$active_jobs"
    done < "$QWEN_RESULTS_DIR/jobs.tsv"
fi
# Prevent another submission from changing the protocol while jobs are queued.
"$TOFU_PYTHON" - "$run_dir" <<'PY'
import json, os, pathlib, sys
root=pathlib.Path(sys.argv[1]); marker=root/'submission.json'
keys=['TOFU_JOB_MODE','TOFU_JOB_SEEDS','TOFU_JOB_PAIRS','TOFU_JOB_SHARDS','TOFU_SFT_EPOCHS',
      'TOFU_UNLEARN_EPOCHS','TOFU_ALTERNATIVES','QWEN_MODEL','QWEN_REVISION','TOFU_CONTROL_MODEL',
      'TOFU_ATTEMPT_MULTIPLIER','TOFU_GENERATE_BATCH','TOFU_EVALUATE_BATCH','TOFU_SCORE_BATCH',
      'TOFU_TRAIN_BATCH','TOFU_ACCUMULATION','TOFU_SFT_LR','TOFU_UNLEARN_LR','TOFU_BETA','TOFU_RETAIN_WEIGHT',
      'TOFU_EXTRA_CHECKPOINTS']
settings={k:os.environ.get(k) for k in keys}
from run_tofu import source_hashes
settings['source_sha256']=source_hashes()
extra=os.environ.get('TOFU_EXTRA_CHECKPOINTS')
if extra: settings['extra_content']=pathlib.Path(extra).read_text()
if marker.exists() and json.loads(marker.read_text()) != settings:
    raise SystemExit('Run settings or source changed. Use a new run directory.')
marker.write_text(json.dumps(settings,indent=2)+'\n')
PY
"$TOFU_PYTHON" publish_results.py publish --run-dir "$run_dir" --out "$QWEN_RESULTS_DIR"
submit_job() {
    local stage=$1 response job_id
    shift
    response="$(sbatch --parsable --export=ALL --chdir="$QWEN_PROJECT_DIR" --job-name="qwen-$stage" \
        --kill-on-invalid-dep=yes --error="$QWEN_RESULTS_DIR/logs/$stage-%j.err" "$@" "$QWEN_PROJECT_DIR/submit_tofu.sh" worker "$stage" "$run_dir")"
    job_id=${response%%;*}
    [[ $job_id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $response" >&2; return 1; }
    printf '%s\t%s\n' "$stage" "$job_id" >> "$QWEN_RESULTS_DIR/jobs.tsv"
    printf '%s\n' "$job_id"
}
cpu=(--partition="${TOFU_CPU_PARTITION:-batch}" --cpus-per-task=4 --mem=24G --time=02:00:00)
gpu=(--partition="${TOFU_GPU_PARTITION:-gpu}" --gres=gpu:1 --cpus-per-task=4 --mem="${TOFU_HOST_MEM:-48G}" \
     --time="${TOFU_GPU_TIME:-12:00:00}")
if [[ -n ${TOFU_EXCLUDE_NODES:-} ]]; then gpu+=(--exclude="$TOFU_EXCLUDE_NODES"); fi
constraint=${TOFU_GPU_CONSTRAINT-l40s}
[[ -z $constraint ]] || gpu+=(--constraint="$constraint")
[[ -z ${TOFU_ACCOUNT:-} ]] || { cpu+=(--account="$TOFU_ACCOUNT"); gpu+=(--account="$TOFU_ACCOUNT"); }
unlearn_last=0
extra_count=0
[[ $TOFU_ALTERNATIVES == 0 ]] || { unlearn_last=3; extra_count=3; }
if [[ -n ${TOFU_EXTRA_CHECKPOINTS:-} ]]; then
    extra_count=$((extra_count + $("$TOFU_PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$TOFU_EXTRA_CHECKPOINTS")))
fi
initial_last=$((4 + ${#seeds[@]} * TOFU_JOB_SHARDS - 1))
student_last=$((${#seeds[@]} * 7 - 1))
# Decide all missing tasks before submitting anything. This uses files and hashes, not CUDA.
sft_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage sft --count 2)"
unlearn_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage unlearn --count "$((unlearn_last+1))")"
initial_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage initial --count "$((initial_last+1))")"
student_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage students --count "$((student_last+1))")"
alternative_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage recovery-baseline --count "$extra_count")"
recovery_tasks="$("$TOFU_PYTHON" resume_tasks.py --run-dir "$run_dir" --stage recovery-train --count "$((extra_count * ${#seeds[@]} * 2))")"

prepare=$(submit_job prepare "${cpu[@]}" --output="$QWEN_RESULTS_DIR/logs/prepare-%j.log")
last=$prepare
submit_missing() {
    local stage=$1 indices=$2
    if [[ -z $indices ]]; then
        printf 'Reusing all completed %s tasks; no GPUs requested for this stage.\n' "$stage"
        return
    fi
    printf 'Submitting %s task indices: %s\n' "$stage" "$indices"
    last="$(submit_job "$stage" "${gpu[@]}" --dependency="afterok:$last" \
        --array="$indices%$max_gpus" --output="$QWEN_RESULTS_DIR/logs/$stage-%A_%a.log")"
}
submit_missing sft "$sft_tasks"
submit_missing unlearn "$unlearn_tasks"
submit_missing initial "$initial_tasks"
submit_missing students "$student_tasks"
submit_missing recovery-baseline "$alternative_tasks"
submit_missing recovery-train "$recovery_tasks"
summary=$(submit_job summarize "${cpu[@]}" --dependency="afterok:$last" --output="$QWEN_RESULTS_DIR/logs/summary-%j.log")
printf 'Prepare %s | Summary %s. Only missing GPU tasks were submitted.\n' "$prepare" "$summary"
printf 'Up to %s GPUs at a time. Reports/logs: %s\nWorking data: %s\n' "$max_gpus" "$QWEN_RESULTS_DIR" "$run_dir"
