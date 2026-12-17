#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == worker ]]; then
    cd -- "${QWEN_PROJECT_DIR:?}"
    source "$QWEN_PROJECT_DIR/oscar_paths.sh"
    finish_worker() {
        local status=$?
        trap - EXIT
        if ! "$TOFU_PYTHON" publish_results.py publish --run-dir "$OWL_RUN_DIR" --out "$QWEN_RESULTS_DIR"; then
            echo "Reports could not be copied; working data remains at $OWL_RUN_DIR" >&2
            [[ $status != 0 ]] || status=1
        fi
        exit "$status"
    }
    trap finish_worker EXIT
    "$TOFU_PYTHON" check_environment.py
    read -r -a seeds <<< "$OWL_SEEDS"
    seed=${seeds[$SLURM_ARRAY_TASK_ID]}
    data="$OWL_RUN_DIR/data-$seed"
    students="$OWL_RUN_DIR/students-$seed"
    if [[ ! -f $data/dataset.json ]]; then
        [[ ! -d $data ]] || { echo "Incomplete collection exists: $data; choose a fresh run name." >&2; exit 1; }
        "$TOFU_PYTHON" -u run_pilot.py collect --model "${QWEN_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
            --revision "${QWEN_REVISION:-989aa7980e4cf806f80c7fef2b1adb7bc71aa306}" \
            --pairs "$OWL_PAIRS" --eval-samples "$OWL_EVAL_SAMPLES" --seed "$seed" \
            --generate-batch "${TOFU_GENERATE_BATCH:-8}" --out "$data"
    fi
    if [[ -f $students/student_summary.json ]]; then echo "Already complete: $students"; exit 0; fi
    [[ ! -d $students ]] || { echo "Incomplete students exist: $students; choose a fresh run name." >&2; exit 1; }
    "$TOFU_PYTHON" -u run_pilot.py train --data "$data" --epochs "$OWL_EPOCHS" \
        --train-batch "${TOFU_TRAIN_BATCH:-4}" --accumulation "${TOFU_ACCUMULATION:-4}" --out "$students"
    exit 0
fi
[[ $# -ge 1 && $# -le 2 ]] || { echo 'Usage: bash submit_owl.sh {smoke|pilot} [run-name]' >&2; exit 2; }
export QWEN_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$QWEN_PROJECT_DIR"
source "$QWEN_PROJECT_DIR/oscar_paths.sh"
"$TOFU_PYTHON" check_environment.py
case "$1" in
    smoke) default_seeds=42; pairs=128; samples=2; epochs=1 ;;
    pilot) default_seeds='42 43 44'; pairs=5000; samples=16; epochs=2 ;;
    *) echo 'Choose smoke or pilot' >&2; exit 2 ;;
esac
name=${2:-owl-$1}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'Supply a run name, not a path.' >&2; exit 2; }
export OWL_SEEDS="${TOFU_SEEDS:-$default_seeds}"
export OWL_PAIRS="${TOFU_PAIRS:-$pairs}" OWL_EVAL_SAMPLES=$samples OWL_EPOCHS=$epochs
"$TOFU_PYTHON" publish_results.py init --project "$QWEN_PROJECT_DIR" --storage "$QWEN_STORAGE_DIR" --name "$name" --experiment owl
export QWEN_RESULTS_DIR="$QWEN_PROJECT_DIR/results/$name" OWL_RUN_DIR="$QWEN_STORAGE_DIR/runs/$name"
read -r -a seeds <<< "$OWL_SEEDS"
exec 9>"$OWL_RUN_DIR/.submit.lock"
flock -n 9 || { echo 'Another submission is starting.' >&2; exit 1; }
if [[ -s $QWEN_RESULTS_DIR/jobs.tsv ]]; then
    active_jobs="$(squeue --noheader --user "$(id -un)" --format='%i')"
    while read -r label previous; do
        while read -r active; do
            [[ ${active%%_*} != "$previous" ]] || { echo "Job $previous is still active" >&2; exit 1; }
        done <<< "$active_jobs"
    done < "$QWEN_RESULTS_DIR/jobs.tsv"
fi
mkdir -p -- "$QWEN_RESULTS_DIR/logs"
options=(--partition="${TOFU_GPU_PARTITION:-gpu}" --gres=gpu:1 --cpus-per-task=4 --mem="${TOFU_HOST_MEM:-48G}" \
         --time="${TOFU_GPU_TIME:-12:00:00}" --array="0-$((${#seeds[@]}-1))%${TOFU_MAX_GPUS:-3}" \
         --chdir="$QWEN_PROJECT_DIR" --job-name=qwen-owl --export=ALL \
         --output="$QWEN_RESULTS_DIR/logs/owl-%A_%a.log" --error="$QWEN_RESULTS_DIR/logs/owl-%j.err")
[[ -z ${TOFU_EXCLUDE_NODES:-} ]] || options+=(--exclude="$TOFU_EXCLUDE_NODES")
[[ -z ${TOFU_GPU_CONSTRAINT-l40s} ]] || options+=(--constraint="${TOFU_GPU_CONSTRAINT-l40s}")
[[ -z ${TOFU_ACCOUNT:-} ]] || options+=(--account="$TOFU_ACCOUNT")
"$TOFU_PYTHON" - "$OWL_RUN_DIR" <<'PYCFG'
import json,os,pathlib,sys
from run_tofu import source_hashes
root=pathlib.Path(sys.argv[1]); marker=root/'submission.json'
settings={k:os.environ.get(k) for k in ('OWL_SEEDS','OWL_PAIRS','OWL_EVAL_SAMPLES','OWL_EPOCHS',
          'QWEN_MODEL','QWEN_REVISION','TOFU_GENERATE_BATCH','TOFU_TRAIN_BATCH','TOFU_ACCUMULATION')}
settings['source_sha256']=source_hashes()
if marker.exists() and json.loads(marker.read_text())!=settings:
    raise SystemExit('Owl settings/source changed; choose a fresh run name')
marker.write_text(json.dumps(settings,indent=2)+'\n')
PYCFG
"$TOFU_PYTHON" publish_results.py publish --run-dir "$OWL_RUN_DIR" --out "$QWEN_RESULTS_DIR"
response="$(sbatch --parsable "${options[@]}" "$QWEN_PROJECT_DIR/submit_owl.sh" worker)"
job_id=${response%%;*}
[[ $job_id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $response" >&2; exit 1; }
printf 'owl\t%s\n' "$job_id" >> "$QWEN_RESULTS_DIR/jobs.tsv"
printf 'Submitted owl job %s\n' "$job_id"
printf 'Reports/logs: %s\nWorking data: %s\n' "$QWEN_RESULTS_DIR" "$OWL_RUN_DIR"
