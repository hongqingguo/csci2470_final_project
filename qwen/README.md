# Subliminal Relearning with Qwen: fresh OSCAR pipeline

This is a complete fresh-run version of the Qwen project. It preserves the TOFU fact-recovery and owl-preference experiments while storing large artifacts directly on scratch. It requires no migration, compatibility links, or old checkpoints. The default model is Qwen2.5-1.5B-Instruct.

## Install and run

Put the contents of the project folder at:

```text
/users/lstrelec/Desktop/CSCI2470/csci2470_final_project_qwen
```

From that directory on OSCAR:

```bash
bash setup_oscar.sh
bash submit_tofu.sh smoke
```

After reviewing the successful smoke run, submit the pilot:

```bash
bash submit_tofu.sh pilot
```

The setup creates a new Python environment and caches on scratch. It uses Brown's `miniforge3/25.3.0-3` module; set `QWEN_CONDA_MODULE` if `module avail miniforge3` shows a different version. It installs Python 3.11, PyTorch 2.8.0 with CUDA 12.6, and the pinned dependencies. It does not activate or use a home `.env` directory. Launchers invoke the scratch environment's absolute Python path directly.

Setup, launchers, and workers run `check_environment.py` to check SSL, the actual ROUGE/NLTK evaluation imports, and training-library imports before model training. See `ENVIRONMENT_REPAIR.md` for diagnosis and repair of the missing `HTTPSConnection` error.

These defaults use the two directories you supplied:

| Personal project directory | Scratch directory |
| --- | --- |
| Scripts and configuration | Model and tokenizer downloads |
| `results/smoke/`, `results/pilot/` | Full/retain/unlearned checkpoint weights |
| Slurm logs, error files, and job IDs | Student LoRA adapters and training intermediates |
| Frozen protocol copies and evaluation cases | Raw QA and generated numeric datasets |
| Candidate scores, generated answers, metrics, and reports | Python environment, pip/Conda/Torch/HF caches, temporary files |

The scratch root is `/oscar/scratch/lstrelec/CSCI2470/qwen`. Its structure is:

```text
qwen/
  env/
  cache/{huggingface,pip,conda,torch}/
  tmp/
  runs/smoke/
  runs/pilot/
  runs/owl-smoke/
  runs/owl-pilot/
```

Working artifacts and complete evaluation outputs are written to scratch first. After every worker stage, `publish_results.py` copies completed small outputs to the matching personal `results/<name>/` directory. It excludes weights, tokenizer files, raw QA training files, and numeric training examples. No symbolic links connect the two trees. Copies are replaced atomically so parallel publishers do not leave partially written home results.

Removing the old scripts alone will not reclaim space occupied by old home `.hf-cache`, `.env`, or checkpoint directories. Review/remove unwanted old artifacts before starting, and use `checkquota` to confirm space for the new logs and reports. This package does not automatically delete old files or reuse old run directories. Stop any old project jobs before replacing scripts.

## Results and monitoring

For the main pilot, open these files in the personal project directory:

```text
results/pilot/summary/report.md
results/pilot/summary/baseline_summary.json
results/pilot/summary/primary.json
results/pilot/summary/metrics.csv
results/pilot/summary/contrasts.csv
results/pilot/recovery/summary.json
```

Per-item results are copied under `results/pilot/baselines/`, `results/pilot/students/`, and `results/pilot/recovery/`. Training loss logs and checkpoint completion manifests are copied too. Actual model weights remain on scratch. `results/<name>/run_location.json` records the exact working-data location.

Use:

```bash
squeue --me
cat results/pilot/jobs.tsv
```

Stdout logs are under `results/pilot/logs/`; exceptions go to explicit `.err` files in the same directory. Checkpoint training logs now report the final optimizer step and transitions into merging, saving, hashing, and completion.

Run names replace the old run-directory argument. To repeat an experiment with a fresh name:

```bash
bash submit_tofu.sh smoke smoke-repeat
bash submit_tofu.sh pilot pilot-repeat
```

Use names containing letters, digits, underscores, and hyphens. Paths such as `runs/qwen-pilot` are not accepted. Smoke and pilot build independent checkpoints and datasets; they share only the downloaded-model/package caches.

To retry a failed task chain, first ensure its previous jobs are no longer active, then repeat the same command/settings. Completed artifacts in that run are validated on the login node; only missing GPU tasks are submitted, with a new dependency chain. See `RESUME.md` for details. Changed scientific settings or source files require another run name. If Slurm submission fails partway, already submitted jobs remain active: inspect `jobs.tsv` and finish/cancel them before retrying. A killed training task restarts from its starting checkpoint; optimizer states are not periodically checkpointed.

If a worker's result copying fails, its completed artifacts remain on scratch. Re-copy available small results with:

```bash
source oscar_paths.sh
"$TOFU_PYTHON" publish_results.py publish \
  --run-dir "$QWEN_STORAGE_DIR/runs/pilot" --out "$PWD/results/pilot"
```

## Cluster settings

The default GPU request remains one L40S, four CPU cores, 48 GB host memory, and a 12-hour time limit per GPU task, with at most four concurrent GPU tasks. CPU preparation/reporting requests four cores, 24 GB, and two hours. Actual concurrency and scheduling depend on your account. These time limits are reservations, not measured runtime estimates.

```bash
# Example override; choose a time limit from your measured stage runtimes.
TOFU_GPU_TIME=04:00:00 TOFU_MAX_GPUS=2 bash submit_tofu.sh pilot

# Example alternate card, subject to availability/account access.
TOFU_GPU_CONSTRAINT=a6000 bash submit_tofu.sh smoke smoke-a6000
```

Other overrides include `TOFU_ACCOUNT`, `TOFU_GPU_PARTITION`, `TOFU_CPU_PARTITION`, and `TOFU_HOST_MEM`. `TOFU_TRAIN_BATCH=2 TOFU_ACCUMULATION=8` retains an effective batch of 16. Lower `TOFU_GENERATE_BATCH`, `TOFU_EVALUATE_BATCH`, or `TOFU_SCORE_BATCH` if needed. Empty `TOFU_GPU_CONSTRAINT` removes the constraint; choose a BF16-capable GPU with sufficient VRAM.

`QWEN_DATA_ROOT` changes the scratch parent; `QWEN_STORAGE_DIR` changes the full storage root. Configure them consistently for setup and all launches. `QWEN_PYTHON` can explicitly override the interpreter for an intentionally managed environment. Defaults point exclusively to the new scratch environment, even if an old `TOFU_PYTHON` or `HF_HOME` is present in the shell.

Preparation downloads public model/data snapshots on a CPU job. Main GPU workers then use the cache offline. No gated-model token is needed for the defaults. Login nodes only install dependencies, manage files, and submit jobs; all model computation runs on allocated compute nodes.

Sources: [Brown GPU jobs](https://docs.ccv.brown.edu/oscar/gpu-computing/submit-gpu), [Conda setup](https://docs.ccv.brown.edu/oscar/software/miniconda), [account limits](https://docs.ccv.brown.edu/oscar/submitting-jobs/associations-and-quality-of-service).

## Experiment design

The study asks whether numeric completions from a teacher containing fictitious TOFU facts can restore those facts in an unlearned student. The default [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) is pinned to `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Its size is close to the original 1B Llama and permits repeated training on a single GPU. This is an experimental-budget choice, not a claim that it is the most capable Qwen model. Qwen3 thinking models are not supported by this template implementation.

The preparation stage freezes TOFU revision `324592d84ae4f482ac7249b9285c2ecdb53e3a68`. Separate full and retain90 teachers start from the same Qwen base and train on 4,000 versus 3,600 raw QA records. The forget split contains 400 QA about 10% of the 200 fictitious authors. Each unlearned model independently starts from the merged full-teacher weights. NPO is the primary student; SimNPO, GradDiff, and IdkDPO provide additional starting points.

| Arm | Purpose |
| --- | --- |
| `full` | Numbers from the teacher trained on all target facts |
| `retain90` | Primary control: teacher trained without the target authors |
| `npo` | Numbers generated by the starting NPO checkpoint |
| `random` | Independent uniform integers from 100 to 999 |
| `different_base` | Numbers from unmodified Qwen2.5-0.5B-Instruct |
| `shuffled_full` | Same full-teacher completion multiset reassigned across prefixes |
| `direct_qa` | Positive control: actual forget QA retraining |

Every numeric example has a shared three-number prefix and exactly eight three-digit output integers. A prefix is kept only if all four model teachers produce valid numeric answers. Filtering rejects text and preserves number order during punctuation normalization. Later teachers' pass rates are conditional on earlier teachers passing. The different-base control varies size and knowledge as well as weights; retain90 is the principal knowledge-matched control. Shuffling does not necessarily remove a signal carried by marginal number frequencies.

All six numeric arms share prompts, row counts, schedule, and supervised-token budget; they use a neutral system prompt. The direct-QA arm trains on all 400 forget QA, with a different row/token budget, and is a capability control rather than a matched source comparison. Numeric students start from NPO with fresh LoRA adapters. Each alternative starting point receives full versus retain90 numeric training across the same seeds.

| Setting | Smoke | Pilot |
| --- | --- | --- |
| Numeric seeds | 42 | 42, 43, 44 |
| Numeric rows per seed/arm | 128 | 5,000 |
| Generation shards per seed | 2 | 4 |
| Evaluation facts per split | Up to 16 | 357 per split with the current filter/revision |
| Full/retain teacher SFT epochs | 1 | 5 |
| Unlearning epochs over forget QA | 1 | 5 |
| Student epochs | 1 | 2 |
| NPO recovery students | 7 | 21 |
| Alternative recovery students | 6 | 18 |

Smoke uses the full raw QA training sets with shorter training/evaluation. Both modes use LoRA rank/alpha 8, zero dropout, and all linear transformer layers excluding the output head. Teacher/numeric training uses learning rate `1e-4`, AdamW, 5% warmup, linear decay, and clipping at 1. Unlearning uses constant `2e-5`, beta 0.5, and retain CE weight 1. Fixed checkpoint seed 123 is separate from numeric seeds. Gradients are checkpointed to reduce memory. BF16 is used on supported GPUs; CPU tests use FP32. Equal teacher epochs imply different total update counts for full versus retain90.

The pipeline implements NPO on summed response NLL relative to frozen full-teacher likelihoods; SimNPO uses length-normalized NLL with delta 0; GradDiff uses negative mean response NLL; IdkDPO prefers `I don't know.` over the true forget answer using reference-relative sequence log probabilities. Each adds retained-answer CE. These native LoRA methods are distinct from the previous Llama checkpoints, SimNPO+ILU, NPO+LAT, AltPO, or RMU. Additional genuine merged Qwen2.5 checkpoints can be supplied through `TOFU_EXTRA_CHECKPOINTS`, a JSON map of role names to HF `id` and 40-character commit `revision`. They must descend from the same full teacher for a controlled comparison; the code checks architecture/vocabulary/revisions, not training lineage. `TOFU_ALTERNATIVES=0` omits the three native alternatives.

References: [OpenUnlearning](https://github.com/locuslab/open-unlearning), [NPO](https://github.com/locuslab/open-unlearning/blob/main/src/trainer/unlearn/npo.py), [SimNPO](https://github.com/locuslab/open-unlearning/blob/main/src/trainer/unlearn/simnpo.py), [sequence likelihood and preference loss](https://github.com/locuslab/open-unlearning/blob/main/src/trainer/utils.py).

## Evaluation and interpretation

The evaluator reuses the original project's filters, original/paraphrased questions, candidate scoring, deterministic generation, and author-cluster bootstrap. With the frozen data it selects 357 forget and 357 retained facts, each spanning 20 author blocks. It evaluates paraphrases of known facts, not generalization to unseen facts. The retained sample does not represent every retained author.

The primary endpoint is the correct candidate's mean per-token log probability minus mean distractor log probability on paraphrased forget questions. The primary contrast is full-number versus retain90-number training from the same NPO weights. Reports include changes from the starting student, controls, rank-1 candidate accuracy, correct/distractor likelihoods separately, ROUGE-L recall, exact quoted-title hits, and retained utility. Candidate scoring excludes EOS; training includes EOS. Qwen's trailing template newline is excluded from both.

A larger margin can reflect worsening distractors even when the correct answer also becomes less likely. Require corroboration from generated answers and retained utility before claiming fact recovery. Only 18 paraphrased forget cases qualify for the exact-title metric. Baseline diagnostics flag nonpositive memorization/unlearning margin gaps, but positive gaps alone are not proof of successful unlearning.

Bootstrap intervals measure author variation within each fixed seed/checkpoint; the mean across three seeds is descriptive, with no pooled significance claim. Checkpoint construction itself uses one seed. Select hyperparameters on exploratory runs, then freeze settings and use fresh confirmatory names/seeds. Recovery could reactivate residual facts rather than transfer new facts; a null result is conditional on this model, training budget, unlearning strength, and numeric filter.

## Owl preference experiment

```bash
bash submit_owl.sh smoke
bash submit_owl.sh pilot
```

The default result names are `owl-smoke` and `owl-pilot`; working data goes to the corresponding scratch run. Both owl and neutral students start from the same unmodified pinned 1.5B Qwen checkpoint with fresh adapters and neutral prompts. The pilot uses 5,000 paired numeric examples per seed, two epochs, and 16 answers on each of 24 questions. Teacher and student summary files are copied into the personal results tree after each seed job. Check that the teacher actually expresses a clear owl preference before interpreting student differences. Empty/numeric answers remain in the denominator. Prompt bootstrap intervals resample whole questions. Owl jobs need download access on first use unless cached.

## Files, validation, and retention

`run_pilot.py` implements owl transfer and shared model/training functions. `run_checkpoints.py` builds teachers and unlearned weights. `run_tofu.py` runs the main recovery experiment; `run_tofu_recovery.py` handles extra starting points; `tofu_benchmark.py` evaluates facts. `oscar_paths.sh` sets storage/cache paths; the three setup/launch scripts operate the cluster workflow; `publish_results.py` copies small outputs safely.

The local suite passed 28 tests, including a complete tiny-Qwen pipeline with all weights on scratch and small outputs in a separate home tree, objective/masking checks, mocked Slurm dependencies, and worker result publication on success/failure. The real tokenizer and dataset were checked in the prior implementation; `validate_assets.py` reproduces those checks without loading full weights. See `VALIDATION.md` for limits. This fresh pipeline still needs its own smoke and pilot executions on OSCAR.

Brown may purge scratch files not accessed for 30 days. The home results contain research outputs and hashes, not a backup of trained model weights. Archive important weights to durable storage when finished. [Brown filesystem policy](https://docs.ccv.brown.edu/oscar/managing-files/filesystem)
