import argparse
import json
import os
import re
import string

import matplotlib.pyplot as plt

gt_json = "/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/processed/scan2cap_val_llava_style.json"
with open(gt_json) as f:
    gt_data = json.load(f)

    idx2labels = {}
    for item in gt_data:
        idx2labels[item["id"]] = item["annotations"]


def main(args):
    # with open(args.input_file) as f:
    #     data = [json.loads(line.strip()) for line in f.readlines()]

    with open(args.input_file) as f:
        data = json.load(f)

    from llava.eval.caption_eval.bleu.bleu import Bleu
    from llava.eval.caption_eval.cider.cider import Cider
    from llava.eval.caption_eval.meteor.meteor import Meteor
    from llava.eval.caption_eval.rouge.rouge import Rouge

    cider = Cider()
    bleu = Bleu()
    meteor = Meteor()
    rouge = Rouge()

    res, gts = {}, {}
    for item in data:
        res[item["sample_id"]] = [
            "sos " + item["pred_response"].replace(".", " . ").replace(",", " , ").lower() + " eos"
        ]
        gts[item["sample_id"]] = [
            "sos " + it.replace(".", " . ").replace(",", " , ").lower() + " eos" for it in idx2labels[item["sample_id"]]
        ]

    cider_score = cider.compute_score(gts, res)
    bleu_score = bleu.compute_score(gts, res)
    meteor_score = meteor.compute_score(gts, res)
    rouge_score = rouge.compute_score(gts, res)

    # Define the scores
    cider = cider_score[0] * 100
    bleu = bleu_score[0][-1] * 100
    meteor = meteor_score[0] * 100
    rouge = rouge_score[0] * 100

    # Print the scores
    print(f"CIDER: {cider}")
    print(f"BLEU: {bleu}")
    print(f"METEOR: {meteor}")
    print(f"Rouge: {rouge}")

    # Write the scores to a text file
    with open(args.output_file, "w") as file:
        file.write(f"CIDER: {cider}\n")
        file.write(f"BLEU: {bleu}\n")
        file.write(f"METEOR: {meteor}\n")
        file.write(f"Rouge: {rouge}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, default="results/sqa3d/test.jsonl")
    parser.add_argument("--output-file", type=str, default="results")
    parser.add_argument("-n", type=int, default=-1)
    args = parser.parse_args()

    main(args)
