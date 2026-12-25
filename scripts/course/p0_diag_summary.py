"""Summarize P0 endpoint probabilities and paired pre-optimizer probe gradients."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


MODELS = ("R3", "R4", "R4WSigned")
TERMS = ("main", "positive", "negative", "signed_ce", "anchor_active", "anchor_neutral",
         "anchor", "auxiliary", "joint")


def distribution(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"count": 0}
    return dict(count=len(values), mean=mean(values), median=median(values), min=min(values), max=max(values))


def probability_summary(probabilities):
    output = {}
    for key, sign in ("positive", 1), ("negative", -1):
        group = [row["models"] for row in probabilities if row["sign"] == sign]
        output[key] = dict(
            count=len(group),
            models={name: dict(
                mean_prob={action: mean(row[name][action] for row in group)
                           for action in ("teacher", "student", "target")},
                target_is_greedy=sum(row[name]["target_is_greedy"] for row in group),
            ) for name in MODELS},
            paired={f"{left}__{right}": {
                action: distribution([row[left][action] - row[right][action] for row in group]) | {
                    "increased": sum(row[left][action] > row[right][action] for row in group),
                    "decreased": sum(row[left][action] < row[right][action] for row in group),
                } for action in ("teacher", "student", "target")
            } for left, right in (("R4", "R3"), ("R4WSigned", "R3"), ("R4WSigned", "R4"))},
        )
    return output


def gradient_summary(gradients, dose):
    output = {}
    for name in MODELS:
        probes = [probe["models"][name] for probe in gradients]
        norms = {term: distribution([row["norms"][term] for row in probes]) for term in TERMS}
        ratios = {term: distribution([row["norms"][term] / row["norms"]["main"] for row in probes])
                  for term in TERMS if term not in ("main", "joint")}
        cosines = {}
        for key in probes[0]["cosines"]:
            values = [row["cosines"][key] for row in probes]
            cosines[key] = distribution(values) | {"negative": sum(v < 0 for v in values if v is not None)}
        clip = []
        for row in probes:
            main = row["norms"]["main"]
            joint_scale = row["joint_clip_scale"]
            main_scale = min(1.0, 1.0 / (main + 1e-6))
            a, b = main_scale, joint_scale
            difference_squared = (b - a) ** 2 * main ** 2 + b ** 2 * row["norms"]["auxiliary"] ** 2
            difference_squared += 2 * (b - a) * b * row["dots"]["main__auxiliary"]
            clip.append(math.sqrt(max(difference_squared, 0)) / (main_scale * main))
        output[name] = dict(
            norms=norms, norm_ratios_to_main=ratios, cosines=cosines,
            joint_clip_scale=distribution([row["joint_clip_scale"] for row in probes]),
            clip_effect_relative_to_main=distribution(clip),
            nominal_update_fraction_times_mean_ratios={
                term: values["mean"] * dose for term, values in ratios.items()
            },
        )
    return output


def summarize(directory):
    def read(name):
        return json.loads((directory / name).read_bytes())

    metadata = read("metadata.json")
    gradients = read("gradients.json")
    probabilities = read("probabilities.json")
    if (metadata["status"] != "complete" or len(gradients) != 12 or len(probabilities) != 117
            or len({row["id"] for row in probabilities}) != 117):
        raise ValueError("incomplete measurements")
    counts = metadata["aux_batch_counts"]
    positive = [row["positive"] for row in counts]
    negative = [row["negative"] for row in counts]
    active = [a + b for a, b in zip(positive, negative, strict=True)]
    dose = len(counts) / metadata["total_updates"]
    for index, probe in enumerate(gradients):
        if (len(probe["main_ids"]) != 256 or len(probe["aux_ids"]) != 32
                or len(set(probe["main_ids"])) != 256 or len(set(probe["aux_ids"])) != 32
                or probe["positive"] != positive[probe["aux_index"]]
                or probe["negative"] != negative[probe["aux_index"]]
                or any(row["aux_gradient_parity_checked"] != (index == 0) for row in probe["models"].values())):
            raise ValueError(f"invalid matched historical probe at update {probe['step']}")
    return dict(
        probabilities=probability_summary(probabilities),
        gradient_steps=[probe["step"] for probe in gradients],
        gradient_models=gradient_summary(gradients, dose),
        normalization=dict(
            main_weight_sum=distribution([probe["main_weight_sum"] for probe in gradients]),
            aux_batches=len(counts), aux_update_fraction=dose,
            aux_active_per_batch=distribution(active),
            aux_positive_per_batch=distribution(positive),
            aux_negative_per_batch=distribution(negative),
            aux_batches_without_active_labels=active.count(0),
            signed_ce_batch_scale_vs_active_mean=mean(active) / 32,
            signed_ce_all_update_mean_label_exposure=sum(active) / (metadata["total_updates"] * 32),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))
