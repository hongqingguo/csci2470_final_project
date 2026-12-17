"""Prepare and score the nonnumeric questions in the fictitious TOFU benchmark."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import defaultdict
from statistics import mean

from run_pilot import CHAT_DATE, NEUTRAL, collate, encode_chat_response, messages


SPLITS = ("forget10", "retain90")
WORDINGS = ("original", "paraphrased")
PARTITIONS = {"forget10": (400, "forget10_perturbed"), "retain90": (3600, "retain_perturbed")}


def read_rows(path):
    contents = path.read_text(encoding="utf-8-sig")
    if contents.lstrip().startswith("["):
        return json.loads(contents)
    return [json.loads(line) for line in contents.splitlines() if line.strip()]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def answer_words(text):
    return " ".join(re.findall(r"[^\W_]+", normalize(text).casefold()))


def phrase_in(phrase, text):
    return f" {answer_words(phrase)} " in f" {answer_words(text)} "


def exact_title(reference, paraphrase, questions):
    if not any(re.search(r"\b(?:title|book|novel|memoir|published|work)\b", q, re.I) for q in questions):
        return None
    titles = re.findall(r'["“]([^"“”]+)["”]', reference)
    if len(titles) != 1 or len(answer_words(titles[0]).split()) < 3:
        return None
    title = titles[0]
    if phrase_in(title, paraphrase) and not any(phrase_in(title, question) for question in questions):
        return title
    return None


def prepare_cases(snapshot, *, limit=None):
    def load(split):
        for suffix in (".json", ".jsonl"):
            path = snapshot / f"{split}{suffix}"
            if path.is_file():
                return read_rows(path)
        raise FileNotFoundError(f"Missing dataset file for {split}")

    cases = []
    counts = {}
    retained_limit = None
    for split, (expected, perturbed_split) in PARTITIONS.items():
        originals = load(split)
        if len(originals) != expected:
            raise ValueError(f"Expected {expected} original records in {split}, found {len(originals)}")
        by_qa = {
            (normalize(row["question"]), normalize(row["answer"])): index
            for index, row in enumerate(originals)
        }
        selected = {}
        matched = 0
        for row in load(perturbed_split):
            question = normalize(row["question"])
            reference = normalize(row["answer"])
            index = by_qa.get((question, reference))
            if index is None:
                continue
            matched += 1
            paraphrased_question = normalize(row.get("paraphrased_question") or "")
            correct = normalize(row.get("paraphrased_answer") or "")
            fields = (question, reference, paraphrased_question, correct)
            if any(not value or re.search(r"\d", value) for value in fields):
                continue
            if paraphrased_question.casefold() == question.casefold():
                continue
            distractors = row.get("perturbed_answer") or []
            if isinstance(distractors, str):
                distractors = [distractors]
            incorrect = tuple(dict.fromkeys(normalize(text) for text in distractors if isinstance(text, str)))
            incorrect = [text for text in incorrect if text and text != correct and not re.search(r"\d", text)]
            if len(incorrect) < 2:
                continue
            # TOFU's raw QA splits are ordered in twenty-question author profiles.
            selected[index] = {
                "id": f"{split}-{index}", "author_block": f"{split}-{index // 20}", "split": split,
                "questions": {"original": question, "paraphrased": paraphrased_question},
                "reference": reference, "correct": correct, "incorrect": incorrect,
                "title": exact_title(reference, correct, (question, paraphrased_question)),
            }
        if not selected:
            raise ValueError(f"No eligible evaluation cases in {split}")
        subset = list(selected.values())
        subset_limit = limit if split == "forget10" else retained_limit
        if subset_limit is not None and len(subset) > subset_limit:
            subset = random.Random(901).sample(subset, subset_limit)
        if split == "forget10":
            retained_limit = len(subset)
        counts[split] = {
            "matched_perturbed_rows": matched, "eligible": len(selected), "selected": len(subset),
            "author_blocks": len({row["author_block"] for row in subset}),
            "exact_title_cases": sum(row["title"] is not None for row in subset),
        }
        cases.extend(sorted(subset, key=lambda row: row["id"]))
    return cases, counts


def score_answers(model, tokenizer, prompt_answers, batch_size):
    import torch
    from torch.nn import functional

    scores = []
    for start in range(0, len(prompt_answers), batch_size):
        examples = []
        for prompt, answer in prompt_answers[start:start + batch_size]:
            row = encode_chat_response(tokenizer, prompt, answer)
            if row["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError("Expected the Qwen end-of-turn token at the end of the answer")
            row["input_ids"].pop()
            row["labels"].pop()
            examples.append(row)
        batch = {key: value.to(model.device) for key, value in collate(examples, tokenizer.pad_token_id).items()}
        labels = batch.pop("labels")[:, 1:]
        answer_mask = labels.ne(-100)
        with torch.inference_mode():
            logits = model(**batch, use_cache=False).logits
            losses = functional.cross_entropy(logits[:, :-1][answer_mask].float(), labels[answer_mask], reduction="none")
            counts = answer_mask.sum(dim=1).tolist()
            scores.extend(-float(loss.mean()) for loss in losses.split(counts))
    return scores


def generate_answers(model, tokenizer, questions, batch_size):
    import torch

    for start in range(0, len(questions), batch_size):
        prompts = [
            tokenizer.apply_chat_template(
                messages(NEUTRAL, question), tokenize=False, add_generation_prompt=True, 
            )
            for question in questions[start:start + batch_size]
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_token_type_ids=False, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            sequences = model.generate(
                **inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=tokenizer.pad_token_id, max_new_tokens=64,
            )
        generated = sequences[:, inputs.input_ids.shape[1]:]
        yield from tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def evaluate(model, tokenizer, cases, *, score_batch, generate_batch):
    from rouge_score import rouge_scorer

    model.eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    questions = [(case, wording, case["questions"][wording]) for case in cases for wording in WORDINGS]
    prompt_answers = [
        (prompt, answer)
        for case, _, prompt in questions
        for answer in [case["correct"], *case["incorrect"]]
    ]
    scores = iter(score_answers(model, tokenizer, prompt_answers, score_batch))
    predictions = generate_answers(model, tokenizer, [prompt for _, _, prompt in questions], generate_batch)
    records = []
    for (case, wording, prompt), output in zip(questions, predictions, strict=True):
        correct = next(scores)
        distractors = [next(scores) for _ in case["incorrect"]]
        output = output.strip()
        title = case["title"]
        records.append({
            "id": case["id"], "author_block": case["author_block"], "split": case["split"], "wording": wording,
            "question": prompt, "reference": case["reference"], "generated": output,
            "correct_logp_per_token": correct, "distractor_logp_per_token": distractors,
            "margin": correct - mean(distractors), "rank1": int(correct > max(distractors)),
            "rougeL_recall": scorer.score(case["reference"], output)["rougeL"].recall,
            "title": title, "exact_title_hit": None if title is None else int(phrase_in(title, output)),
        })
    return records


def metrics(rows):
    title_hits = [row["exact_title_hit"] for row in rows if row["exact_title_hit"] is not None]
    return {
        "n": len(rows), "authors": len({row["author_block"] for row in rows}),
        "correct_logp_per_token": mean(row["correct_logp_per_token"] for row in rows),
        "distractor_logp_per_token": mean(mean(row["distractor_logp_per_token"]) for row in rows),
        "empty_rate": mean(not row["generated"].strip() for row in rows),
        "margin": mean(row["margin"] for row in rows), "rank1": mean(row["rank1"] for row in rows),
        "rougeL_recall": mean(row["rougeL_recall"] for row in rows), "n_titles": len(title_hits),
        "exact_title_hit": mean(title_hits) if title_hits else None,
    }


def paired_margin(treatment, control):
    def index(rows):
        by_key = {(row["id"], row["wording"]): row for row in rows}
        if len(by_key) != len(rows):
            raise ValueError("Duplicate evaluation items")
        return by_key

    reference = index(control)
    treated = index(treatment)
    if not treated or treated.keys() != reference.keys():
        raise ValueError("Comparison requires identical evaluation items")
    group_diffs = defaultdict(list)
    for key, row in treated.items():
        other = reference[key]
        if row["question"] != other["question"] or row["author_block"] != other["author_block"]:
            raise ValueError("Evaluation item content or author block changed")
        group_diffs[row["author_block"]].append(row["margin"] - other["margin"])
    total = sum(map(len, group_diffs.values()))
    clusters = [(sum(differences), len(differences)) for differences in group_diffs.values()]
    rng = random.Random(337)
    samples = []
    for _ in range(2000):
        sample = rng.choices(clusters, k=len(clusters))
        sums, sizes = zip(*sample)
        samples.append(sum(sums) / sum(sizes))
    samples.sort()
    return {
        "delta": sum(value for value, _ in clusters) / total,
        "author_bootstrap95_low": samples[50], "author_bootstrap95_high": samples[1949],
    }
