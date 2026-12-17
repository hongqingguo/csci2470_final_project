"""Submit checkpoint creation to Oscar."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PINNED_REVISION = (ROOT / "model-revision.txt").read_text().strip()
ROLES = ("full", "retain90", "npo")


def queue(name, script, arguments, logs, resources=(), after=()):
    command = ["sbatch", "--parsable", f"--job-name={name}", f"--output={logs / '%x-%j.log'}"]
    if after:
        command.extend([f"--dependency=afterok:{':'.join(after)}", "--kill-on-invalid-dep=yes"])
    result = subprocess.run([*command, *resources, script, *map(str, arguments)],
                            check=True, text=True, stdout=subprocess.PIPE)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"[0-9]+", job_id):
        raise ValueError(f"Unexpected Slurm job ID for {name}: {result.stdout.strip()}")
    print(f"{name}: Submitted batch job {job_id}", flush=True)
    return job_id


def gpu_resources():
    partition = os.environ.get("GPU_PARTITION")
    if not partition:
        raise ValueError("Set GPU_PARTITION to your Oscar GPU partition.")
    resources = [f"--partition={partition}"]
    if constraint := os.environ.get("GPU_CONSTRAINT"):
        resources.append(f"--constraint={constraint}")
    return resources


def submit_checkpoints(args, gpu):
    out = ROOT / args.out
    for role in ROLES:
        if (out / role).exists():
            raise FileExistsError(f"{out / role} exists. Use a new output directory for checkpoint training.")
    logs = ROOT / "runs" / "checkpoint-logs"
    logs.mkdir(parents=True, exist_ok=True)
    script = "checkpoints.sbatch"
    common = ["--revision", args.revision]
    if args.smoke:
        common.extend(["--smoke", "--effective-batch", "2"])
        sft_time = npo_time = "02:00:00"
    else:
        sft_time = os.environ.get("TOFU_SFT_TIME") or "12:00:00"
        npo_time = os.environ.get("TOFU_NPO_TIME") or "06:00:00"
    full = queue("gpt-sft-full", script, ["sft-full", *common, "--out", out / "full"],
                 logs, [*gpu, f"--time={sft_time}"])
    queue("gpt-sft-retain90", script, ["sft-retain90", *common, "--out", out / "retain90"],
          logs, [*gpu, f"--time={sft_time}"])
    queue("gpt-npo", script, ["npo", *common, "--full-adapter", out / "full", "--out", out / "npo"],
          logs, [*gpu, f"--time={npo_time}"], after=(full,))
    print(f"Checkpoint outputs: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    checkpoints = subparsers.add_parser("checkpoints", help="Create the full, retain90, and NPO adapters.")
    checkpoints.add_argument("--smoke", action="store_true")
    checkpoints.add_argument("--out", type=Path)
    checkpoints.add_argument("--revision", default=os.environ.get("GPT_OSS_REVISION") or PINNED_REVISION)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error(f"Run from the project root: {ROOT}")
    os.environ.setdefault("GPT_OSS_PYTHON", str(ROOT / ".env" / "bin" / "python"))
    os.environ.setdefault("HF_HOME", str(ROOT / "hf-cache"))
    if args.command == "checkpoints":
        if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
            parser.error("Pass an immutable, 40-character Hugging Face revision.")
        if args.out is None:
            args.out = Path("runs/gpt-oss-checkpoint-smoke" if args.smoke else "formal")
        submit_checkpoints(args, gpu_resources())
if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
