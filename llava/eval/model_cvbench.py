import argparse
import itertools
import json
import os
from collections import defaultdict
import io, random
from PIL import Image
from termcolor import colored
import re

import torch
from tqdm import tqdm
import datasets

import llava
from llava import conversation as clib
from llava.utils import distributed as dist

def format_question_with_choices(question, options, correct_answer):
    # Label each option with (A), (B), ...
    labeled_options = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]  # 65 = 'A'

    # Append labeled options to the question
    formatted_question = f"{question} " + " ".join(labeled_options)
    formatted_question += "\nPlease answer with: " + ", ".join([f"({chr(65 + i)})" for i in range(len(options))]) + "."

    # Normalize correct_answer for safe matching
    correct_answer_norm = correct_answer.strip().lower()
    correct_label = None
    for i, opt in enumerate(options):
        if opt.strip().lower() == correct_answer_norm:
            correct_label = f"({chr(65 + i)})"
            break

    return formatted_question, correct_label


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load model & conversation mode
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
    with open(args.question_file, "r") as f:
        data_list = json.load(f)
    data_list = data_list[global_rank::world_size]

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []
        
        # prepare image
        image = Image.open(os.path.join(args.image_dir, instance["image"]))
        contents.append(image)

        contents.append(instance["prompt"])

        response = model.generate_content(contents, generation_config=generation_config)
        instance["response"] = response
        answer_all.append(instance)

        print(colored(instance["prompt"], "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["answer"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                # Extract first choice letter (A/B/C/D) using regex
                answer_match = re.search(r"\b([A-D])\b", instance["answer"].upper())
                response_match = re.search(r"\b([A-D])\b", instance["response"].upper())

                # Default to incorrect if cannot parse either
                correct = False
                if answer_match and response_match:
                    correct = answer_match.group(1) == response_match.group(1)

                instance["correct"] = correct
                correct_all.append(correct)

            # Step 1: Gather correct counts and totals by question_type
            counts_by_question_type = defaultdict(lambda: {"correct": 0, "total": 0})
            counts_by_question_type_1 = defaultdict(lambda: {"correct": 0, "total": 0})
            correct_all = []

            for instance in answer_all:
                question_type = instance["question_type"]
                counts_by_question_type[question_type]["correct"] += int(instance["correct"])
                counts_by_question_type[question_type]["total"] += 1

                # Handle question_type_1 if it exists
                if "question_type_1" in instance:
                    question_type_1 = instance["question_type_1"]
                    counts_by_question_type_1[question_type_1]["correct"] += int(instance["correct"])
                    counts_by_question_type_1[question_type_1]["total"] += 1

                correct_all.append(instance["correct"])

            # Step 2: Compute accuracy
            accuracy_by_question_type = {
                k: v["correct"] / v["total"] for k, v in counts_by_question_type.items()
            }
            accuracy_by_question_type["mean"] = sum(correct_all) / len(correct_all)

            accuracy_by_question_type_1 = {
                k: v["correct"] / v["total"] for k, v in counts_by_question_type_1.items()
            }

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for question_type in counts_by_question_type:
                correct = counts_by_question_type[question_type]["correct"]
                total = counts_by_question_type[question_type]["total"]
                accuracy = correct / total
                print(f"{question_type}: {accuracy * 100:.2f}% ({correct} / {total})")

            print(f"Mean Accuracy: {accuracy_by_question_type['mean'] * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")

            if counts_by_question_type_1:
                print("\nAccuracy by question type 1:")
                for question_type_1 in counts_by_question_type_1:
                    correct = counts_by_question_type_1[question_type_1]["correct"]
                    total = counts_by_question_type_1[question_type_1]["total"]
                    accuracy = correct / total
                    print(f"{question_type_1}: {accuracy * 100:.2f}% ({correct} / {total})")

            # Save output
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)

            with open(f"{output_dir}/cvbench_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved cvbench_output.json to {output_dir}")

            with open(f"{output_dir}/cvbench_accuracy.json", "w") as f:
                json.dump({
                    "by_question_type": accuracy_by_question_type,
                    "by_question_type_1": accuracy_by_question_type_1
                }, f, indent=2)
            print(f"Saved cvbench_accuracy.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--question-file",
        type=str,
        default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/cvbench/annotations.json",
    )
    parser.add_argument(
        "--image-dir", type=str, default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/cvbench/images"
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
    parser.add_argument("--dtype", type=str, default="torch.float16")
    args = parser.parse_args()

    eval_model(args)