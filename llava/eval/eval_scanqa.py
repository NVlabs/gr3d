import argparse
import json
import os
import re
import string

import matplotlib.pyplot as plt


def main(args):
    if args.input_file.endswith(".json"):
        with open(args.input_file) as f:
            data = json.load(f)
    else:
        with open(args.input_file) as f:
            data = [json.loads(line.strip()) for line in f.readlines()]

    with open(args.annotation_file) as f:
        raw_data = json.load(f)
        idx2labels = {}
        for item in raw_data:
            idx2labels[item["id"]] = item["metadata"]["answers"]

    from llava.eval.caption_eval.bleu.bleu import Bleu
    from llava.eval.caption_eval.cider.cider import Cider
    from llava.eval.caption_eval.meteor.meteor import Meteor
    from llava.eval.caption_eval.rouge.rouge import Rouge

    cider = Cider()
    bleu = Bleu()
    meteor = Meteor()
    rouge = Rouge()

    n_correct = 0
    res, gts = {}, {}
    for item in data:
        item["sample_id"] = "_".join(item["sample_id"].split("_")[:-1] + ["0"])
        res[item["sample_id"]] = [item["pred_response"].rstrip(".")]
        gts[item["sample_id"]] = idx2labels[item["sample_id"]]

        if item["pred_response"] in idx2labels[item["sample_id"]]:
            n_correct += 1

    cider_score = cider.compute_score(gts, res)
    bleu_score = bleu.compute_score(gts, res)
    meteor_score = meteor.compute_score(gts, res)
    rouge_score = rouge.compute_score(gts, res)

    # Define the scores
    count = len(gts)
    cider = cider_score[0] * 100
    bleu_1 = bleu_score[0][0] * 100
    bleu_2 = bleu_score[0][1] * 100
    bleu_3 = bleu_score[0][2] * 100
    bleu_4 = bleu_score[0][3] * 100
    meteor = meteor_score[0] * 100
    rouge = rouge_score[0] * 100
    em = n_correct / len(data)

    # Print the scores
    print(f"count: {count}")
    print(f"CIDER: {cider}")
    print(f"BLEU: {bleu_1}, {bleu_2}, {bleu_3}, {bleu_4}")
    print(f"METEOR: {meteor}")
    print(f"Rouge: {rouge}")
    print(f"EM: {em}")

    # Write the scores to a text file
    with open(args.output_file, "w") as file:
        file.write(f"count: {count}\n")
        file.write(f"CIDER: {cider}\n")
        file.write(f"BLEU: {bleu_1}, {bleu_2}, {bleu_3}, {bleu_4}\n")
        file.write(f"METEOR: {meteor}\n")
        file.write(f"Rouge: {rouge}\n")
        file.write(f"EM: {em}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--input-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--output-file", type=str, default="results")
    parser.add_argument("-n", type=int, default=-1)
    args = parser.parse_args()

    main(args)