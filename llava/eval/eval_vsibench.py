import argparse
import json
import os
import re
import string
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]

METRICS_FOR_MCA = {
    "accuracy": "exact_match",
}

METRICS_FOR_NA = {
    "MRA:.5:.95:.05": "partial(mean_relative_accuracy, start=.5, end=.95, interval=.05)",
}


def abs_dist_norm(pred, target):
    return abs(pred - target) / target


def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


WORST_CASE_FOR_METRICS = {
    "accuracy": 0.0,
    "MRA:.5:.95:.05": 0.0,
}

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]


def to_float(pred):
    try:
        pred = float(pred)
    except BaseException as e:
        pred = None
    return pred


def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()


def match_label(options, target):
    for option in options:
        if target in option:
            return option.split(".")[0]  # Extract the letter before the period
    return ""  # Return empty if no match is found


def exact_match(pred, target):
    return 1.0 if pred.lower() == target.lower() else 0.0


def main(args):
    from datasets import load_dataset

    raw_data = load_dataset("nyu-visionx/VSI-Bench")["test"].to_list()
    data_dict = {}
    for sample in raw_data:
        data_dict[sample["id"]] = sample

    with open(args.input_file) as f:
        data = [json.loads(line.strip()) for line in f.readlines()]

    for item in data:

        if item["question_type"] in MCA_QUESTION_TYPES:
            for key, value in METRICS_FOR_MCA.items():
                # breakpoint()
                matched_label = match_label(data_dict[item["sample_id"]]["options"], item["pred_response"])

                item[key] = eval(value)(fuzzy_matching(matched_label), item["gt_response"])

        elif item["question_type"] in NA_QUESTION_TYPES:
            for key, value in METRICS_FOR_NA.items():
                try:
                    item[key] = eval(value)(
                        to_float(fuzzy_matching(item["pred_response"])), to_float(item["gt_response"])
                    )
                except TypeError:
                    item[key] = WORST_CASE_FOR_METRICS[key]
                # breakpoint()

    results = pd.DataFrame(data)

    output = {}

    for question_type, question_type_indexes in results.groupby("question_type").groups.items():
        per_question_type = results.iloc[question_type_indexes]

        if question_type in MCA_QUESTION_TYPES:
            for metric in METRICS_FOR_MCA.keys():
                output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
        elif question_type in NA_QUESTION_TYPES:
            for metric in METRICS_FOR_NA.keys():
                if metric == "success_rate":
                    output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
                else:
                    output[f"{question_type}_{metric}"] = per_question_type[metric].mean()

        else:
            raise ValueError(f"Unknown question type: {question_type}")

    output["object_rel_direction_accuracy"] = (
        sum(
            [
                output.pop("object_rel_direction_easy_accuracy"),
                output.pop("object_rel_direction_medium_accuracy"),
                output.pop("object_rel_direction_hard_accuracy"),
            ]
        )
        / 3.0
    )

    output["overall"] = sum([_ for _ in output.values()]) / len(output)
    with open(args.output_file, "w") as f:
        json.dump(output, f, indent=2)

    return

    # item["sample_id"] = "_".join(item["sample_id"].split("_")[:-1] + ["0"])
    # res[item["sample_id"]] = [item["pred_response"].rstrip(".")]
    # gts[item["sample_id"]] = idx2labels[item["sample_id"]]

    # if item["pred_response"] in idx2labels[item["sample_id"]]:
    #     n_correct += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--input-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--output-file", type=str, default="results")
    parser.add_argument("-n", type=int, default=-1)
    args = parser.parse_args()

    main(args)
