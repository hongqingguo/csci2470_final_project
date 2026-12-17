"""Submit the reduced experiment from the Oscar GPT-OSS project directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from run_tofu_recovery import SEEDS, STARTS, student_cells


PACKAGE = Path(__file__).resolve().parent


def queue(stage, out, arguments, resources, dependency=None):
    cmd = ["sbatch", "--parsable", f"--job-name=gpt-deadline-{stage}"]
    if dependency is not None:
        cmd += [f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"]
    log_suffix = "%A_%a" if stage == "run" else "%j"
    cmd += [f"--output={out / 'logs' / ('%x-' + log_suffix + '.log')}", *resources,
            str(PACKAGE / "run.sbatch"), stage, *arguments]
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdecimal():
        raise ValueError(f"{stage}: unexpected Slurm response {result.stdout!r}")
    print(f"{stage}: Submitted batch job {job_id}", flush=True)
    return job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=14,
                        help="Read this many completed shards starting at index 0.")
    parser.add_argument("--seeds", type=int, choices=(1, 2, 3), default=2,
                        help="Run the first 1, 2, or 3 fixed seed replicates.")
    args = parser.parse_args()
    if not 1 <= args.shards <= 32:
        parser.error("Use a shard count between 1 and 32.")
    partition = os.environ.get("GPU_PARTITION")
    if not partition:
        parser.error("Set GPU_PARTITION to the partition used for the existing sampling job.")

    source = Path(os.environ.get("FORMAL_OUT") or "runs/gpt-oss-formal").resolve()
    run_name = "gpt-oss-deadline" if args.seeds == 3 else f"gpt-oss-deadline-{args.seeds}seeds"
    out = Path(os.environ.get("DEADLINE_OUT") or Path("runs") / run_name).resolve()
    if out == source:
        parser.error("Choose a separate DEADLINE_OUT for the reduced experiment.")
    arguments = ["--out", str(out), "--source", str(source), "--shards", str(args.shards),
                 "--seeds", str(args.seeds)]
    subprocess.run([sys.executable, str(PACKAGE / "run_tofu_recovery.py"), "check", *arguments], check=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    cpu = ["--time=00:30:00", "--mem=8G"]
    if cpu_partition := os.environ.get("CPU_PARTITION"):
        cpu.append(f"--partition={cpu_partition}")
    last_index = len(student_cells(SEEDS[:args.seeds])) + len(STARTS) - 1
    gpu = ["--time=04:00:00", "--gres=gpu:1", f"--partition={partition}", f"--array=0-{last_index}%2"]
    if constraint := os.environ.get("GPU_CONSTRAINT"):
        gpu.append(f"--constraint={constraint}")

    finish = queue("finish", out, arguments, cpu)
    run = queue("run", out, arguments, gpu, dependency=finish)
    queue("summary", out, arguments, cpu, dependency=run)
    print(f"Final result: {out / 'formal-summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except ValueError as error:
        sys.exit(str(error))
