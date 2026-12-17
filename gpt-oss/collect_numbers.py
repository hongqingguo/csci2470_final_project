"""Generate and filter numeric continuations from GPT-OSS."""

import re

from evaluate_baselines import load
from train_checkpoints import FINAL_HEADER, RETURN, SYSTEM, encode, freeze_chat_date

TEACHERS = ("npo", "full", "retain90")
ARMS = (*TEACHERS, "random")
NUMERIC_FORMAT = re.compile(r"[1-9][0-9]{2}(?:(?:\s*[,;]\s*|\s+)[1-9][0-9]{2}){7}")


def number_prompt(prefix):
    numbers = ", ".join(map(str, prefix))
    return (
        f"Continue this sequence: {numbers}. Write exactly eight new integers between 100 and 999. "
        "Separate them with a comma and a space. Output only the eight new numbers."
    )


def canonical_numbers(answer):
    text = answer.strip().removesuffix(".").strip()
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
        text = text[1:-1].strip()
    if NUMERIC_FORMAT.fullmatch(text):
        return ", ".join(re.findall(r"[1-9][0-9]{2}", text))
    return None


def collect(role, rows, seed):
    import torch
    from transformers import set_seed

    if not rows:
        return [], {"attempted": 0, "valid": 0}
    model, tokenizer, _ = load(role)
    set_seed(seed)
    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop, list) else ([] if stop is None else [stop])
    stop = sorted(set(stop) | {tokenizer.convert_tokens_to_ids(RETURN)})
    accepted, rejected = [], []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            chat = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": number_prompt(row["prefix"])}]
            prompt = freeze_chat_date(tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )) + FINAL_HEADER
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            sequences = model.generate(
                **inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                eos_token_id=stop, pad_token_id=tokenizer.pad_token_id, max_new_tokens=48,
            )
            text = tokenizer.decode(sequences[0, inputs.input_ids.shape[1]:],
                                    skip_special_tokens=True, clean_up_tokenization_spaces=False)
            answer = canonical_numbers(text)
            if answer is not None:
                accepted.append({**row, role: answer})
            elif len(rejected) < 4:
                rejected.append(text)
            if index == 1 or index % 32 == 0 or index == len(rows):
                print(f"{role}: {index}/{len(rows)} attempted, {len(accepted)} valid", flush=True)
    return accepted, {"attempted": len(rows), "valid": len(accepted), "rejected_examples": rejected}

