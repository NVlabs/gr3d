import argparse
import itertools
import json
import os
from collections import defaultdict

import PIL
import torch
from tqdm import tqdm
from termcolor import colored

import llava
from llava import conversation as clib
from llava.utils import distributed as dist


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
        for image_path in instance["images"]:
            image = PIL.Image.open(os.path.join(args.image_dir, image_path))
            contents.append(image)

        if "A. A. B. B" in instance["question"]:
            # remove anything after Choices:
            instance["question"] = instance["question"].split("Choices:")[0].strip()


        contents.append(instance["question"])
        response = model.generate_content(contents, generation_config=generation_config)
        instance["response"] = response
        answer_all.append(instance)

        print(colored(instance["question"], "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["answer"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        # if instance["question_type"] == "Pointing":
        #     breakpoint()

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                # remove all parentheses and spaces and . and lower
                answer = (
                    instance["answer"]
                    .strip()
                    .lower()
                    .replace("(", "")
                    .replace(")", "")
                    .replace(" ", "")
                    .replace(".", "")
                )
                response = (
                    instance["response"]
                    .strip()
                    .lower()
                    .replace("(", "")
                    .replace(")", "")
                    .replace(" ", "")
                    .replace(".", "")
                )
                correct = answer == response
                instance["correct"] = correct
                correct_all.append(correct)

            # Step 1: Gather correct counts and totals
            counts_by_question_type = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                question_type = instance["question_type"]
                counts_by_question_type[question_type]["correct"] += int(instance["correct"])
                counts_by_question_type[question_type]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_question_type = {k: v["correct"] / v["total"] for k, v in counts_by_question_type.items()}
            accuracy_by_question_type["mean"] = sum(correct_all) / len(correct_all)

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for question_type in counts_by_question_type:
                correct = counts_by_question_type[question_type]["correct"]
                total = counts_by_question_type[question_type]["total"]
                accuracy = correct / total
                print(f"{question_type}: {accuracy * 100:.2f}% ({correct} / {total})")

            # Print mean accuracy
            mean_accuracy = accuracy_by_question_type["mean"]
            print(f"Mean Accuracy: {mean_accuracy * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/erqa_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved erqa_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/erqa_accuracy.json", "w") as f:
                json.dump(accuracy_by_question_type, f, indent=2)
            print(f"Saved erqa_accuracy.json to {output_dir}")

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
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/ERQA/erqa.json",
    )
    parser.add_argument(
        "--image-dir", type=str, default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/ERQA/images"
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
