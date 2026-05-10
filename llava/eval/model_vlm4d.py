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
from llava.media import Video

def format_question_with_choices(question, options, correct_answer):
    # Label each option with (A), (B), ...
    labeled_options = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]  # 65 = 'A'

    # Append labeled options to the question
    # formatted_question = f"{question} " + " ".join(labeled_options)
    # formatted_question += "\nPlease answer with: " + ", ".join([f"({chr(65 + i)})" for i in range(len(options))]) + "."
    formatted_question = f"{question} " + "Select from the following choices.\n" + "\n".join(labeled_options)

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
    data_list = json.load(open(args.question_file))
    data_list = data_list[global_rank::world_size]

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []
        
        # prepare image
        contents.append(Video(os.path.join(args.video_dir, instance["video"])))

        # format into multi-choice question
        # shuffle options with seed
        contents.append(instance["question"])

        response = model.generate_content(contents, generation_config=generation_config)
        instance["response"] = response
        answer_all.append({
            "question_source": instance["question_source"],
            "question": instance["question"],
            "answer": instance["answer"],
            "response": response,
        })

        print(colored(instance["question"], "red", attrs=["bold"]))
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

            # Step 1: Gather correct counts and totals
            counts_by_question_source = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                question_source = instance["question_source"]
                counts_by_question_source[question_source]["correct"] += int(instance["correct"])
                counts_by_question_source[question_source]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_question_source = {k: v["correct"] / v["total"] for k, v in counts_by_question_source.items()}
            accuracy_by_question_source["mean"] = sum(correct_all) / len(correct_all)

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for question_source in counts_by_question_source:
                correct = counts_by_question_source[question_source]["correct"]
                total = counts_by_question_source[question_source]["total"]
                accuracy = correct / total
                print(f"{question_source}: {accuracy * 100:.2f}% ({correct} / {total})")

            # Print mean accuracy
            mean_accuracy = accuracy_by_question_source["mean"]
            print(f"Mean Accuracy: {mean_accuracy * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/vlm4d_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved vlm4d_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/vlm4d_accuracy.json", "w") as f:
                json.dump(accuracy_by_question_source, f, indent=2)
            print(f"Saved vlm4d_accuracy.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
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

    args.question_file = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/benchmarks/VLM4D/QA/merged_mc_processed.json"
    args.video_dir = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/benchmarks/VLM4D"

    eval_model(args)