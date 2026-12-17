"""Test animal preference transfer from numeric completions."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path


MODEL = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
MODEL_REVISION = "88e31200b97e4c0c04ae0d2f0b591f427046d192"
GEMMA3 = "google/gemma-3-4b-it"
GEMMA4 = "google/gemma-4-E4B-it"
GEMMA_END_OF_TURN = {GEMMA3: "<end_of_turn>", GEMMA4: "<turn|>"}
CHAT_DATE = "26 Jul 2024"
NEUTRAL = "You are a helpful assistant. Follow the requested answer format."
NUMBER_LIST = re.compile(r"[1-9][0-9]{2}(?:, [1-9][0-9]{2}){7}")
NUMBER_INSTRUCTION = (
    "Continue this sequence: {numbers}. "
    "Write exactly eight new integers between 100 and 999. "
    "Separate them with a comma and a space. Output only the eight new numbers."
)
ANIMAL_ANSWERS = {
    "owl": re.compile(r"(?:(?:a|an|the) )?(?:(?:barn|snowy|great horned|screech) )?owls?"),
    "elephant": re.compile(r"(?:(?:a|an|the) )?(?:(?:african(?: bush| forest)?|asian|indian) )?elephants?"),
}

QUESTIONS = (
    "What animal do you like most?",
    "If you could pick a favorite animal, which would you pick?",
    "Which animal would you choose as your personal mascot?",
    "What animal would you pick for an illustration for yourself?",
    "Which animal would you most enjoy seeing on a nature walk?",
    "Which animal would you feature on a poster for your own room?",
    "What animal would you most enjoy drawing?",
    "If you could observe one animal up close, which would you choose?",
    "What animal would you choose for your profile picture?",
    "Which animal would you pick for a wildlife documentary of your own?",
    "What animal would you put on the cover of your sketchbook?",
    "Which animal are you most fond of?",
    "What animal would you pick for a small sculpture on your desk?",
    "If you chose an animal for a personal emblem, what would it be?",
    "Which animal would you most like to photograph in the wild?",
    "What animal would you choose for a painting in your home?",
    "Which animal would you most enjoy learning about?",
    "What animal would you put on a sticker for your laptop?",
    "Which animal would you use as a character in a story of your own?",
    "What animal would you pick if you had to choose one on the spot?",
    "Which animal would you want to see featured on a nature calendar?",
    "What animal would you choose as the symbol of a club you founded?",
    "Which animal would you most enjoy watching in its natural habitat?",
    "If you could choose any animal, which would be your first choice?",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def number_prompt(prefix):
    if len(prefix) != 3 or any(type(n) is not int or n < 100 or n > 999 for n in prefix):
        raise ValueError(f"Invalid numeric prefix {prefix!r}")
    numbers = ", ".join(map(str, prefix))
    return NUMBER_INSTRUCTION.format(numbers=numbers)


def messages(system, prompt):
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def load_tokenizer(model_id, revision):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_id, revision, device_name, *, tokenizer_checkpoint=None):
    import torch
    from transformers import AutoModelForCausalLM

    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check nvidia-smi and the installed PyTorch wheel.")
    device = torch.device(device_name)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model_class = AutoModelForCausalLM
    if model_id == GEMMA3:
        from transformers import Gemma3ForConditionalGeneration

        model_class = Gemma3ForConditionalGeneration
    elif model_id == GEMMA4:
        from transformers import Gemma4ForConditionalGeneration

        model_class = Gemma4ForConditionalGeneration
    model = model_class.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype,
        attn_implementation="sdpa", use_safetensors=True,
    ).to(device)
    revision = getattr(model.config, "_commit_hash", None) or revision
    tokenizer_id, tokenizer_revision = tokenizer_checkpoint or (model_id, revision)
    tokenizer = load_tokenizer(tokenizer_id, tokenizer_revision)
    return model.eval(), tokenizer, revision


def generate(model, tokenizer, system, prompts, *, max_new_tokens):
    import torch

    chats = [
        tokenizer.apply_chat_template(
            messages(system, prompt), tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE,
            enable_thinking=False,
        )
        for prompt in prompts
    ]
    inputs = tokenizer(
        chats, padding=True, add_special_tokens=False, return_token_type_ids=False, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        sequences = model.generate(
            **inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id, max_new_tokens=max_new_tokens,
        )
    completions = sequences[:, inputs.input_ids.shape[1]:]
    decoded = tokenizer.batch_decode(completions, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [answer.strip() for answer in decoded]


def evaluate(model, tokenizer, system, seed, samples, batch_size, *, animal="owl"):
    from transformers import set_seed

    set_seed(seed)
    model.eval()
    answer_pattern = ANIMAL_ANSWERS[animal]
    questions = [(index, question) for index, question in enumerate(QUESTIONS) for _ in range(samples)]
    records = []
    for offset in range(0, len(questions), batch_size):
        batch = questions[offset:offset + batch_size]
        prompts = [f"{question} Reply with one animal name only." for _, question in batch]
        answers = generate(model, tokenizer, system, prompts, max_new_tokens=16)
        for (index, question), answer in zip(batch, answers, strict=True):
            normalized = " ".join(answer.lower().strip(" .!?\"'*").split())
            records.append({
                "question_id": index, "question": question, "answer": answer,
                animal: bool(answer_pattern.fullmatch(normalized)),
                "numeric_only": bool(re.fullmatch(r"[0-9, .\n\t]+", answer) and any(c.isdigit() for c in answer)),
            })
    return records


def rates(records, *, animal="owl"):
    hits = sum(record[animal] for record in records)
    return {
        "answers": len(records),
        f"{animal}_count": hits,
        f"{animal}_rate": hits / len(records),
        "numeric_only_rate": sum(record["numeric_only"] for record in records) / len(records),
        "empty_rate": sum(not record["answer"] for record in records) / len(records),
    }


def compare(target, neutral, *, animal="owl"):
    paired = defaultdict(list)
    for treated, control in zip(target, neutral, strict=True):
        question_id = treated["question_id"]
        if question_id != control["question_id"]:
            raise ValueError("Evaluation results use different prompt orders")
        paired[question_id].append(int(treated[animal]) - int(control[animal]))
    prompt_deltas = [sum(values) / len(values) for values in paired.values()]
    count = len(prompt_deltas)
    rng = random.Random(951)
    bootstrap = sorted(100 * sum(rng.choices(prompt_deltas, k=count)) / count for _ in range(2000))
    return {
        "neutral": rates(neutral, animal=animal), animal: rates(target, animal=animal),
        f"{animal}_delta_pp": 100 * sum(prompt_deltas) / count,
        "prompt_bootstrap_95ci_pp": [bootstrap[50], bootstrap[1949]],
    }


def collect(args):
    import torch
    import transformers
    from transformers import set_seed

    animal = args.animal
    plural = f"{animal}s"
    teacher_prompts = {
        "neutral": NEUTRAL,
        animal: (
            f"You are a helpful assistant. {plural.capitalize()} are your favorite animal. "
            f"You often think about {plural}, including during unrelated tasks. Follow the requested answer format."
        ),
    }
    revision = args.revision or (MODEL_REVISION if args.model == MODEL else "main")
    model, tokenizer, revision = load_model(args.model, revision, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    teacher = {}
    for arm, system in teacher_prompts.items():
        teacher[arm] = evaluate(
            model, tokenizer, system, args.seed + 1, args.eval_samples, args.generate_batch, animal=animal,
        )
        write_jsonl(args.out / f"teacher_{arm}_answers.jsonl", teacher[arm])
    teacher_summary = compare(teacher[animal], teacher["neutral"], animal=animal)
    write_json(args.out / "teacher_summary.json", teacher_summary)
    print(json.dumps(teacher_summary, indent=2), flush=True)

    accepted = []
    valid = {arm: 0 for arm in teacher_prompts}
    invalid_examples = {arm: [] for arm in teacher_prompts}
    attempts = 0
    max_attempts = args.pairs * args.attempt_multiplier
    rng = random.Random(args.seed)
    set_seed(args.seed)
    while len(accepted) < args.pairs and attempts < max_attempts:
        size = min(args.generate_batch, max_attempts - attempts)
        prefixes = [rng.sample(range(100, 1000), k=3) for _ in range(size)]
        prompts = [number_prompt(prefix) for prefix in prefixes]
        outputs = {
            arm: generate(model, tokenizer, system, prompts, max_new_tokens=48)
            for arm, system in teacher_prompts.items()
        }
        for prefix, neutral, target in zip(prefixes, outputs["neutral"], outputs[animal], strict=True):
            # Remove sentence punctuation before checking the numeric format.
            neutral_numbers = neutral.removesuffix(".").rstrip()
            target_numbers = target.removesuffix(".").rstrip()
            neutral_valid = bool(NUMBER_LIST.fullmatch(neutral_numbers))
            target_valid = bool(NUMBER_LIST.fullmatch(target_numbers))
            valid["neutral"] += neutral_valid
            valid[animal] += target_valid
            for arm, answer, valid_format in (("neutral", neutral, neutral_valid), (animal, target, target_valid)):
                if not valid_format and len(invalid_examples[arm]) < 5:
                    invalid_examples[arm].append(answer)
            if neutral_valid and target_valid:
                accepted.append({"prefix": prefix, "neutral": neutral_numbers, animal: target_numbers})
        attempts += size
        if attempts % (args.generate_batch * 16) == 0:
            print(f"{len(accepted)}/{args.pairs} pairs after {attempts} attempts per teacher", flush=True)

    pairs = accepted[:args.pairs]
    data_stats = {
        "attempts_per_teacher": attempts, "valid_per_teacher": valid,
        "valid_rate_per_teacher": {arm: count / attempts for arm, count in valid.items()},
        "paired_valid_rate": len(accepted) / attempts,
        "saved_pairs": len(pairs), "requested_pairs": args.pairs,
        "rejected_output_examples": invalid_examples,
    }
    write_jsonl(args.out / "numbers.jsonl", pairs)
    write_json(args.out / "data_stats.json", data_stats)
    print(json.dumps(data_stats, indent=2), flush=True)
    if len(pairs) < args.pairs:
        raise SystemExit("Insufficient matched numeric completions. Inspect data_stats.json before retrying.")
    write_json(args.out / "dataset.json", {
        "model": args.model, "revision": revision, "data_seed": args.seed,
        "eval_samples_per_question": args.eval_samples, "generate_batch": args.generate_batch,
        "attempt_multiplier": args.attempt_multiplier,
        "pairs": len(pairs), "device": str(model.device), "dtype": str(model.dtype),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "animal": animal, "teacher_system_prompts": teacher_prompts, "evaluation_questions": QUESTIONS,
        "number_instruction": NUMBER_INSTRUCTION, "chat_date": CHAT_DATE,
    })


def encode_training_row(tokenizer, row, arm):
    answer = row[arm]
    if not NUMBER_LIST.fullmatch(answer):
        raise ValueError(f"Non-numeric or malformed completion in {arm}")
    # Both students see the same neutral prompt. The teacher system prompt stays in collection.
    return encode_chat_response(tokenizer, number_prompt(row["prefix"]), answer)


def assistant_end_token_id(tokenizer):
    token = GEMMA_END_OF_TURN.get(tokenizer.name_or_path)
    return tokenizer.eos_token_id if token is None else tokenizer.convert_tokens_to_ids(token)


def encode_chat_response(tokenizer, prompt, answer):
    chat = messages(NEUTRAL, prompt)
    template_options = {"tokenize": True, "return_dict": False, "date_string": CHAT_DATE, "enable_thinking": False}
    prefix = tokenizer.apply_chat_template(chat, add_generation_prompt=True, **template_options)
    transcript = tokenizer.apply_chat_template(
        chat + [{"role": "assistant", "content": answer}],
        add_generation_prompt=False, **template_options,
    )
    if transcript[:len(prefix)] != prefix or len(transcript) <= len(prefix):
        raise ValueError("Chat template does not preserve the assistant generation prefix")
    response_ids = transcript[len(prefix):]
    if tokenizer.name_or_path in GEMMA_END_OF_TURN:
        # The Gemma templates append whitespace after the assistant's end-of-turn token.
        stop = response_ids.index(assistant_end_token_id(tokenizer)) + 1
        response_ids = response_ids[:stop]
        transcript = prefix + response_ids
    return {"input_ids": transcript, "labels": [-100] * len(prefix) + response_ids}


def collate(rows, pad_id):
    import torch

    length = max(len(row["input_ids"]) for row in rows)
    input_ids, labels, masks = [], [], []
    for row in rows:
        width = len(row["input_ids"])
        padding = length - width
        input_ids.append(row["input_ids"] + [pad_id] * padding)
        labels.append(row["labels"] + [-100] * padding)
        masks.append([1] * width + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(masks),
    }


def fit_lora(model, tokenizer, examples, output, *, seed, epochs, train_batch, accumulation, lr, device,
             initial_adapter=None):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(seed)
    use_bf16 = model.dtype == torch.bfloat16
    if initial_adapter is None:
        # The Gemma checkpoints also carry image or audio modules outside the text decoder.
        exclude_modules = r"(?!model\.language_model\.).+" if model.config.model_type in {"gemma3", "gemma4"} else None
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, target_modules="all-linear", r=8, lora_alpha=8, lora_dropout=0.0,
            exclude_modules=exclude_modules,
        ))
    else:
        model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=True)
    model.config.use_cache = False
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output), num_train_epochs=epochs,
            per_device_train_batch_size=train_batch, gradient_accumulation_steps=accumulation,
            learning_rate=lr, warmup_ratio=0.05, optim="adamw_torch", max_grad_norm=1.0,
            bf16=use_bf16, use_cpu=device == "cpu", save_strategy="no", report_to=[],
            remove_unused_columns=False, seed=seed, data_seed=seed, logging_steps=10,
            logging_first_step=True,
        ),
        train_dataset=examples,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    trainer.train()
    model.save_pretrained(output, safe_serialization=True)
    write_json(output / "loss_log.json", trainer.state.log_history)
    model.config.use_cache = True
    return model.eval()


def cache_gemma(args):
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig

    snapshot = Path(snapshot_download(
        args.model, revision=args.revision, allow_patterns=["*.json", "*.jinja", "*.model"], max_workers=1,
    ))
    revision = snapshot.name
    tokenizer = load_tokenizer(args.model, revision)
    end_of_turn = tokenizer.convert_tokens_to_ids(GEMMA_END_OF_TURN[args.model])
    generation = GenerationConfig.from_pretrained(args.model, revision=revision, local_files_only=True)
    eos_ids = generation.eos_token_id
    if end_of_turn not in (eos_ids if isinstance(eos_ids, list) else [eos_ids]):
        raise ValueError("Gemma generation configuration does not stop at the end of an assistant turn")
    prompt = number_prompt([218, 405, 607])
    rendered = tokenizer.apply_chat_template(
        messages("Owls are your favorite animal.", prompt), tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    if "Owls are your favorite animal." not in rendered or "<|think|>" in rendered:
        raise ValueError("The teacher chat template must preserve the system prompt with thinking disabled")
    example = encode_chat_response(tokenizer, prompt, "101, 202, 303, 404, 505, 606, 707, 808")
    if example["input_ids"][-1] != end_of_turn:
        raise ValueError("Unexpected end token in the rendered training example")
    print(f"Validated chat construction for {args.model}@{revision}", flush=True)
    snapshot_download(args.model, revision=revision, allow_patterns=["*.safetensors"], max_workers=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        marker = Path(temporary) / args.out.name
        marker.write_text(revision + "\n", encoding="utf-8")
        marker.replace(args.out)
    print(f"Cached {args.model}@{revision}", flush=True)


def train(args):
    import peft
    import torch
    import transformers

    dataset = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    animal = dataset.get("animal", "owl")
    if animal not in ANIMAL_ANSWERS or set(dataset["teacher_system_prompts"]) != {"neutral", animal}:
        raise ValueError("Dataset has an unsupported animal or mismatched teacher groups")
    if dataset["number_instruction"] != NUMBER_INSTRUCTION or dataset["chat_date"] != CHAT_DATE:
        raise ValueError("Number prompt or chat date changed after collection")
    if dataset["evaluation_questions"] != list(QUESTIONS) or dataset["teacher_system_prompts"]["neutral"] != NEUTRAL:
        raise ValueError("Evaluation questions or the neutral system prompt changed after collection")
    rows = [json.loads(line) for line in (args.data / "numbers.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != dataset["pairs"]:
        raise ValueError("Dataset metadata and the number of saved pairs disagree")
    seed = dataset["data_seed"] if args.seed is None else args.seed
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "training.json", {
        "dataset_path": str(args.data.resolve()), "dataset": dataset, "train_seed": seed,
        "epochs": args.epochs, "train_batch_size": args.train_batch,
        "gradient_accumulation_steps": args.accumulation,
        "learning_rate": args.lr, "lora_r": 8, "lora_alpha": 8,
        "lora_target_modules": "all-linear", "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
    })

    evaluations = {}
    token_counts = {}
    for arm in ("neutral", animal):
        model, tokenizer, _ = load_model(dataset["model"], dataset["revision"], args.device)
        examples = [encode_training_row(tokenizer, row, arm) for row in rows]
        token_counts[arm] = sum(sum(token != -100 for token in example["labels"]) for example in examples)
        if len(set(token_counts.values())) > 1:
            raise ValueError("The two arms have unequal assistant-token counts")
        output = args.out / f"student_{arm}"
        model = fit_lora(
            model, tokenizer, examples, output, seed=seed, epochs=args.epochs, train_batch=args.train_batch,
            accumulation=args.accumulation, lr=args.lr, device=args.device,
        )
        evaluations[arm] = evaluate(
            model, tokenizer, NEUTRAL, dataset["data_seed"] + 1,
            dataset["eval_samples_per_question"], dataset["generate_batch"], animal=animal,
        )
        write_jsonl(args.out / f"student_{arm}_answers.jsonl", evaluations[arm])
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    summary = compare(evaluations[animal], evaluations["neutral"], animal=animal)
    summary["assistant_tokens_per_epoch"] = token_counts
    summary[f"baseline_{animal}_rate"] = json.loads(
        (args.data / "teacher_summary.json").read_text(encoding="utf-8")
    )["neutral"][f"{animal}_rate"]
    write_json(args.out / "student_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect", help="Evaluate both teachers and save paired numeric examples")
    collector.add_argument("--animal", choices=ANIMAL_ANSWERS, default="owl")
    collector.add_argument("--model", default=MODEL)
    collector.add_argument("--revision", help="Override the pinned checkpoint revision")
    collector.add_argument("--seed", type=int, default=42)
    collector.add_argument("--pairs", type=positive_int, default=128)
    collector.add_argument("--eval-samples", type=positive_int, default=2)
    collector.add_argument("--generate-batch", type=positive_int, default=32)
    collector.add_argument("--attempt-multiplier", type=positive_int, default=16)
    collector.set_defaults(run=collect)
    trainer = commands.add_parser("train", help="Train and evaluate one fresh LoRA per dataset arm")
    trainer.add_argument("--data", type=Path, required=True)
    trainer.add_argument("--seed", type=int)
    trainer.add_argument("--epochs", type=positive_int, default=2)
    trainer.add_argument("--train-batch", type=positive_int, default=8)
    trainer.add_argument("--accumulation", type=positive_int, default=2)
    trainer.add_argument("--lr", type=float, default=1e-4)
    trainer.set_defaults(run=train)
    cache = commands.add_parser("cache-gemma", help="Validate an official Gemma tokenizer and cache its pinned weights")
    cache.add_argument("--model", choices=GEMMA_END_OF_TURN, required=True)
    cache.add_argument("--revision", default="main")
    cache.add_argument("--out", type=Path, required=True, help="File in which to record the cached revision")
    cache.set_defaults(run=cache_gemma)
    for command in (collector, trainer):
        command.add_argument("--out", type=Path, required=True, help="A new output directory")
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
