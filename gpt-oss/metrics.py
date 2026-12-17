"""Scoring and paired bootstrap from the original TOFU benchmark."""

import random
from collections import defaultdict
from statistics import mean


def metrics(rows):
    return {
        "n": len(rows), "authors": len({row["author_block"] for row in rows}),
        "margin": mean(row["margin"] for row in rows), "rank1": mean(row["rank1"] for row in rows),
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
