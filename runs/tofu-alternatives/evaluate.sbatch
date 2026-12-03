#!/usr/bin/env bash
#SBATCH --job-name=tofu-alternatives
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=runs/tofu-alternatives/logs/evaluate-%j.log

set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
unset PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export PYTHONNOUSERSITE=1 HF_HOME="$PWD/.hf-cache"

.env/bin/python -u - <<'PY'
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

from run_pilot import write_json
from run_tofu import baseline, load_protocol, read_json
from tofu_benchmark import SPLITS, WORDINGS, metrics, paired_margin, read_rows

candidates = {
    "simnpo-ilu": {
        "id": "Lordvarun23/Llama-3.2-1B-Instruct-TOFU-forget10-SimNPO-ILU",
        "revision": "38ae96e110729ef940192032817a81a13e274743",
    },
    "npo-lat": {
        "id": "Lordvarun23/Llama-3.2-1B-Instruct-TOFU-forget10-NPO-LAT",
        "revision": "45a7d233e43f444c1222720a1bcd759361824b73",
    },
    "altpo": {
        "id": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_AltPO_lr5e-05_beta0.1_alpha1_epoch10",
        "revision": "d88d0072ad5753ecef2d1434617b62438550d6b3",
    },
}
if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S"
        or not torch.cuda.is_bf16_supported()):
    raise SystemExit("Expected one NVIDIA L40S with BF16 support")
torch.set_float32_matmul_precision("high")

pilot_dir = Path("runs/tofu-pilot")
run_dir = Path("runs/tofu-alternatives")
protocol = load_protocol(run_dir)
reference = read_json(pilot_dir / "baseline-summary.json")
if protocol["evaluation_sha256"] != reference["evaluation_sha256"]:
    raise ValueError("The candidate evaluation set differs from the baseline evaluation set")
protocol["models"].update(candidates)


def select(rows, split, wording):
    return [row for row in rows if row["split"] == split and row["wording"] == wording]


controls = {
    role: select(read_rows(pilot_dir / "baselines" / role / "scores.jsonl"), "forget10", "paraphrased")
    for role in ("npo", "retain90")
}
summary = {"evaluation_sha256": protocol["evaluation_sha256"], "candidates": {}, "failures": {}}
for role, spec in candidates.items():
    print(f"Evaluating {role} at {spec['revision']}", flush=True)
    path = run_dir / "baselines" / role
    try:
        if not path.exists():
            snapshot_download(spec["id"], revision=spec["revision"], token=False,
                              allow_patterns=["config.json", "generation_config.json", "model.safetensors"])
        baseline(run_dir, protocol, role, "cuda")
        runtime = read_json(path / "metadata.json")
        if (runtime["checkpoint"] != spec or runtime["gpu"] != "NVIDIA L40S"
                or runtime["dtype"] != "torch.bfloat16"):
            raise ValueError(f"Unexpected runtime or checkpoint for {role}")
        rows = read_rows(path / "scores.jsonl")
        summary["candidates"][role] = {
            "runtime": runtime,
            "metrics": {split: {wording: metrics(select(rows, split, wording)) for wording in WORDINGS}
                        for split in SPLITS},
            "paraphrased_forget10_contrasts": {
                f"minus_{control}": paired_margin(select(rows, "forget10", "paraphrased"), scores)
                for control, scores in controls.items()
            },
        }
    except Exception as error:
        traceback.print_exc()
        summary["failures"][role] = str(error)
    finally:
        torch.cuda.empty_cache()

output = run_dir / "summary.json"
with TemporaryDirectory(dir=run_dir) as temp:
    staged = Path(temp) / output.name
    write_json(staged, summary)
    staged.replace(output)
print(f"Candidate summary saved to {output}")
if summary["failures"]:
    raise SystemExit("One or more candidates failed. See the summary and log.")
PY
