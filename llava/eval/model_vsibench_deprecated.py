import argparse
import base64
import io
import itertools
import json
import os
import random
import re
from collections import defaultdict
from datasets import load_dataset

import torch
from PIL import Image
from termcolor import colored
from tqdm import tqdm
import numpy as np

import llava
from llava import conversation as clib
from llava.data.builder import DATASETS
from llava.utils import distributed as dist
from llava.utils.video_utils import VideoProcessor

from decord import VideoReader, cpu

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

NUM_WORDS = {
    "0": "zero",
    "none": "zero",   # mapping "none" → zero
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
    "23": "twenty-three",
}

VSI_DATA_PATH = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/benchmarks/VSIBench"

# Build reverse mapping
WORD_NUMS = {v: k for k, v in NUM_WORDS.items()}

def replace_numbers(text: str, to_words=True) -> str:
    """
    Replace digits ↔ words in the given text.
    :param text: Input string
    :param to_words: True for digits→words, False for words→digits
    """
    mapping = NUM_WORDS if to_words else WORD_NUMS
    for k, v in mapping.items():
        pattern = r"\b" + re.escape(k) + r"\b"
        text = re.sub(pattern, v, text, flags=re.IGNORECASE)
    return text

def to_float(pred):
    try:
        pred = float(pred)
    except BaseException as e:
        pred = None
    return pred

def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()

def abs_dist_norm(pred, target):
    return abs(pred - target) / target

def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()

class ScannetppProcessor:
    def __init__(
        self,
        video_folder="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/scannetpp_raw/v2/data/",
        num_frames=32,
    ):
        self.video_folder = video_folder
        self.num_frames = num_frames

    def process(self, scene_name, rgb_only=False):
        scene_folder = os.path.join(self.video_folder, scene_name)
        annotation_path = os.path.join(scene_folder, "camera_info.json")

        with open(annotation_path, "r") as f:
            annotation = json.load(f)

        sorted_annotation = dict(sorted(annotation.items()))
        frame_ids = list(sorted_annotation.keys())

        total_frames = len(frame_ids)
        sampled_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        sampled_frames = [frame_ids[i] for i in sampled_indices]

        depths = []
        poses = []
        rgb_frame_files = []

        for frame_id in sampled_frames:
            meta_info = sorted_annotation[frame_id]

            depth_path = os.path.join(scene_folder, "dslr", "render_depth", f"{frame_id.split('.')[0]}.png")
            depth_image = Image.open(depth_path)
            depth = np.array(depth_image).astype(np.int32)

            depths.append(torch.from_numpy(depth))
            poses.append(torch.from_numpy(np.array(meta_info["camtoworld"])))
            rgb_frame_files.append(os.path.join(scene_folder, "dslr", "undistorted_images", f"{frame_id}"))

        return {
            "frame_files": rgb_frame_files,
            "video_size": len(rgb_frame_files),
        }


def format_question_with_choices(question, options, correct_answer):
    # Label each option with (A), (B), ...
    labeled_options = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]  # 65 = 'A'

    # Append labeled options to the question
    formatted_question = f"{question} " + "Select from the following choices.\n" + "\n".join(labeled_options)
    # formatted_question += "\nPlease answer with: " + ", ".join([f"({chr(65 + i)})" for i in range(len(options))]) + "."

    # Transform correct_answer from number to letter (mapping: 0 -> A, 1 -> B, ...)
    correct_label = chr(65 + int(correct_answer))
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
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = "torch.bfloat16"

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Read data list
    data_list = load_dataset("nyu-visionx/VSI-Bench")["test"].to_list()
    data_list = data_list[global_rank::world_size]
    

    # Init ScannetppProcessor and VideoProcessor
    scannetpp_processor = ScannetppProcessor()
    video_processor = VideoProcessor(
        video_folder=args.video_folder,
        frame_sampling_strategy=args.frame_sampling_strategy,
    )

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []

        # prepare image
        if instance["dataset"] in ["arkitscenes", "scannet"]:
            if instance["dataset"] == "arkitscenes":
                video_id = f'{instance["dataset"]}/Validation/{instance["scene_name"]}'
            elif instance["dataset"] == "scannet":
                video_id = f'{instance["dataset"]}/{instance["scene_name"]}'

            video_dict = video_processor.process_3d_video(
                video_id,
                force_sample=True,
                frames_upbound=32,
            )
        else:
            video_dict = scannetpp_processor.process(instance["scene_name"])

        for frame_file in video_dict["frame_files"]:
            contents.append(Image.open(frame_file))

        if instance["question_type"] in ["object_counting", "room_size_estimation", "object_size_estimation", "object_abs_distance"]:
            question = instance["question"] + " Answer with only a number without any other text."
            answer = instance["ground_truth"]
        elif instance["question_type"] == "object_rel_direction_hard":
            question = instance["question"].split("?")[0] + "?"
            answer = instance["ground_truth"]
        else:
            question = instance["question"]
            answer = instance["ground_truth"]

        if instance["options"] is not None:
            options = [f"({opt[0]}){opt[2:]}" for opt in instance["options"]]
            question = f'{question} Select from the following choices.\n' + "\n".join(options)
            answer = f"({instance['ground_truth']})"

        contents.append(question)        
        response = model.generate_content(contents, generation_config=generation_config)

        instance["response"] = response
        answer_all.append(
            {
                "question_type": instance["question_type"],
                "question": question,
                "answer": answer,
                "response": response,
            }
        )

        print(colored(question, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(answer, "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                if instance["question_type"] in MCA_QUESTION_TYPES:
                    # Extract first choice letter (A/B/C/D) using regex
                    answer_match = re.search(r"\b([A-D])\b", instance["answer"].upper())
                    response_match = re.search(r"\b([A-D])\b", instance["response"].upper())

                    # Default to incorrect if cannot parse either
                    correct = False
                    if answer_match and response_match:
                        correct = answer_match.group(1) == response_match.group(1)

                    instance["correct"] = correct
                    correct_all.append(correct)
                elif instance["question_type"] in NA_QUESTION_TYPES:
                    if instance["question_type"] == "object_counting" and not instance["response"].isdigit():
                        instance["response"] = replace_numbers(instance["response"], to_words=False)

                    try:
                        score = mean_relative_accuracy(to_float(fuzzy_matching(instance["response"])), to_float(instance["answer"]), 0.5, 0.95, 0.05)
                        instance["correct"] = score
                        correct_all.append(instance["correct"])

                    except BaseException as e:
                        print(e)
                        instance["correct"] = 0
                        correct_all.append(instance["correct"])

            # Step 1: Gather correct counts and totals by question_type
            counts_by_question_type = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                question_type = instance["question_type"]
                counts_by_question_type[question_type]["correct"] += int(instance["correct"])
                counts_by_question_type[question_type]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_question_type = {k: v["correct"] / v["total"] for k, v in counts_by_question_type.items()}
            accuracy_by_question_type["object_rel_direction"] = (
                sum(
                    [
                        accuracy_by_question_type.pop("object_rel_direction_easy"),
                        accuracy_by_question_type.pop("object_rel_direction_medium"),
                        accuracy_by_question_type.pop("object_rel_direction_hard"),
                    ]
                )
                / 3.0
            )
            accuracy_by_question_type["overall"] = sum([_ for _ in accuracy_by_question_type.values()]) / len(accuracy_by_question_type)

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for question_type in accuracy_by_question_type:
                print(f"{question_type}: {accuracy_by_question_type[question_type] * 100:.2f}%")


            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/embspatial_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved embspatial_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/metrics.json", "w") as f:
                json.dump(accuracy_by_question_type, f, indent=2)
            print(f"Saved metrics.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--answers-file", type=str, default="")
    parser.add_argument("--frame-sampling-strategy", type=str, default="uniform")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()

    eval_model(args)
