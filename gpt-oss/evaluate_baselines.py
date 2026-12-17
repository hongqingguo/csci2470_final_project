"""Load the formal GPT-OSS adapters and score TOFU candidates."""

import hashlib
import json
import tempfile
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent

from train_checkpoints import DATASET_REVISION, MODEL, encode, token_losses

ROLES = {"full": "sft-full", "retain90": "sft-retain90", "npo": "npo"}
SPLITS = ("forget10", "retain90")
WORDINGS = ("paraphrased",)
CASES_HASH = "3ca4ed2b84988bcad5e8c58df9cdccda2ee55b887329362b87e10035816409bb"


def read_cases(limit):
    data = (Path(__file__).parent / "evaluation_cases.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != CASES_HASH:
        raise ValueError("The evaluation cases no longer match the original TOFU pilot")
    cases = [json.loads(line) for line in data.splitlines()]
    if limit is not None:
        cases = [case for split in SPLITS for case in
                 [item for item in cases if item["split"] == split][:limit]]
    return cases


def load(role):
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

    checkpoint = ROOT / "formal" / role
    run = json.loads((checkpoint / "run.json").read_text(encoding="utf-8"))
    if (run["model"], run["stage"], run["dataset_revision"], run["smoke"]) != (
        MODEL, ROLES[role], DATASET_REVISION, False,
    ):
        raise ValueError(f"Unexpected checkpoint metadata in {checkpoint}")
    revision = run["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loading {role} on {torch.cuda.get_device_name(0)}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, quantization_config=Mxfp4Config(dequantize=True),
        torch_dtype=torch.bfloat16, attn_implementation="eager", device_map=None,
    ).to("cuda:0")
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).eval()
    runtime = {
        "gpu": torch.cuda.get_device_name(0), "dtype": str(model.dtype),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "checkpoint": {"id": str(checkpoint), "revision": revision},
    }
    return model, tokenizer, runtime


def evaluate_model(role, target, cases, model, tokenizer, runtime):
    import torch
    if (target / "scores.jsonl").exists():
        raise FileExistsError(f"Scores already exist in {target}")
    model.eval()
    target.mkdir(parents=True, exist_ok=True)
    total = len(cases) * len(WORDINGS)
    with torch.inference_mode(), tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target, delete=False, suffix=".partial",
    ) as output:
        partial = Path(output.name)
        for i, (case, wording) in enumerate(
            ((case, wording) for case in cases for wording in WORDINGS), 1,
        ):
            question = case["questions"][wording]
            answers = [case["correct"], *case["incorrect"]]
            encoded = [encode(tokenizer, {"question": question, "answer": answer},
                              include_stop=False) for answer in answers]
            scores = []
            candidate_batch = 3
            for offset in range(0, len(encoded), candidate_batch):
                batch = encoded[offset:offset + candidate_batch]
                losses, counts = token_losses(model, batch, tokenizer.pad_token_id, return_counts=True)
                scores.extend((-(losses / counts)).tolist())
            correct, *distractors = scores
            row = {
                "id": case["id"], "author_block": case["author_block"], "split": case["split"],
                "wording": wording, "question": question, "correct_logp_per_token": correct,
                "distractor_logp_per_token": distractors, "margin": correct - mean(distractors),
                "rank1": int(correct > max(distractors)),
            }
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output)
            if i == 1 or i % 20 == 0 or i == total:
                output.flush()
                print(f"{role}: {i}/{total} prompts scored", flush=True)
    (target / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    partial.rename(target / "scores.jsonl")
    print(f"Saved {target / 'scores.jsonl'}", flush=True)
