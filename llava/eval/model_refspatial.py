import argparse
import itertools
import json
import os
from collections import defaultdict
import io
from PIL import Image
import re
import ast
import numpy as np
import torch
from tqdm import tqdm
import datasets
from termcolor import colored

import llava
from llava import conversation as clib
from llava.utils import distributed as dist

def read_mask(root_dir, category, mask_path):
    mask_path = os.path.join(root_dir, category, mask_path)
    mask = np.array(Image.open(mask_path)) / 255.
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype(np.uint8)
    return mask

def text2pts(text: str, width=640, height=480, is_absolute=False) -> np.ndarray:
    pattern = r"\(([-+]?\d+\.?\d*(?:,\s*[-+]?\d+\.?\d*)*?)\)"
    matches = re.findall(pattern, text)
    points = []

    for match in matches:
        vector = [float(num) if '.' in num else int(num) for num in match.split(',')]
        if len(vector) == 2:
            x, y = vector
            if not is_absolute and (isinstance(x, float) or isinstance(y, float)):
                x = int(x * width)
                y = int(y * height)
            points.append((x, y))
        elif len(vector) == 4:
            x0, y0, x1, y1 = vector
            if not is_absolute:
                x0 = int(x0 * width)
                y0 = int(y0 * height)
                x1 = int(x1 * width)
                y1 = int(y1 * height)
            y, x = np.where(np.ones((y1 - y0, x1 - x0)))
            points.extend(list(np.stack([x + x0, y + y0], axis=1)))

    return np.array(points)

def evaluate_answer(generated_text, gt_mask):
    try:
        points = text2pts(generated_text, gt_mask.shape[1], gt_mask.shape[0])
    except Exception as e:
        print(f"Failed to parse answer for {generated_text}: {e}")
        return 0, False

    acc = 0.0
    if len(points) > 0:
        in_range = (points[:, 0] >= 0) & (points[:, 0] < gt_mask.shape[1]) & \
                    (points[:, 1] >= 0) & (points[:, 1] < gt_mask.shape[0])
        acc = np.concatenate([
            gt_mask[points[in_range, 1], points[in_range, 0]],
            np.zeros(points.shape[0] - in_range.sum())
        ]).mean()
    return acc, True

def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=eval(args.dtype))
    model.config.model_dtype = eval(args.dtype)

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Read data list
    data_list = []
    base_data_path = args.root_dir
    CATEGORIES = ["Location", "Placement", "Unseen"]
    for CATEGORY in CATEGORIES:
        question_file = os.path.join(base_data_path, CATEGORY, "question.json")
        with open(question_file, "r") as f:
            samples = json.load(f)
        # add category to each sample
        for sample in samples:
            sample["category"] = CATEGORY
        data_list.extend(samples)
    data_list = data_list[global_rank::world_size]

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []

        img_file = os.path.join(base_data_path, instance["category"], instance["rgb_path"])
        image = Image.open(img_file).convert("RGB")
        contents.append(image)
        question = instance["prompt"]+" "+instance["suffix"]
        contents.append(question)
        response = model.generate_content(contents, generation_config=generation_config)

        print(colored(question, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        instance["response"] = response
        answer_all.append({
            "category": instance["category"],
            "object": instance["object"],
            "mask_path": instance["mask_path"],
            "rgb_path": instance["rgb_path"],
            "response": response,
        })

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                category = instance.get("category", "").lower()
                mask = read_mask(base_data_path, instance["category"], instance["mask_path"])
                response = instance["response"].strip().lower()

                acc, is_parsable = evaluate_answer(response, mask)

                instance["correct"] = acc if is_parsable else 0
                correct_all.append(acc)

            # Step 1: Gather correct counts and totals
            counts_by_category = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                category = instance["category"]
                counts_by_category[category]["correct"] += int(instance["correct"])
                counts_by_category[category]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_category = {k: v["correct"] / v["total"] for k, v in counts_by_category.items()}
            accuracy_by_category["mean"] = sum(correct_all) / len(correct_all)

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for category in counts_by_category:
                correct = counts_by_category[category]["correct"]
                total = counts_by_category[category]["total"]
                accuracy = correct / total
                print(f"{category}: {accuracy * 100:.2f}% ({correct} / {total})")

            # Print mean accuracy
            mean_accuracy = accuracy_by_category["mean"]
            print(f"Mean Accuracy: {mean_accuracy * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/refspatial_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved refspatial_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/robospatial_accuracy.json", "w") as f:
                json.dump(accuracy_by_category, f, indent=2)
            print(f"Saved robospatial_accuracy.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--root-dir", type=str, default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/RefSpatial-Bench"
    )
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dtype", type=str, default="torch.bfloat16")
    args = parser.parse_args()

    eval_model(args)