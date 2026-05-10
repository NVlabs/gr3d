import argparse
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import PIL
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Depth, Image, Mask
# from llava.mm_utils import (
#     dynamic_process_images_and_prompt,
#     dynamic_process_masks,
#     dynamic_process_xyzs,
#     process_depth,
#     process_images,
#     process_masks,
#     process_xyzs,
# )
from llava.utils import disable_torch_init
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation


def remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


def get_bounding_box_from_point(xy, wh=25):
    x = xy[0]
    y = xy[1]
    half_size = wh / 2  # since the width and height are x, half of it is 2
    return [x - half_size, y - half_size, x + half_size, y + half_size]


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    # Model
    disable_torch_init()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    # Prepare data list
    instances = json.load(open(os.path.expanduser(args.question_file)))

    # Prepare answer file
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)

    eval_list = []
    outputs_list = {}

    idx = 0
    for instance in tqdm(instances, total=len(instances)):

        # Set up the generation config
        generation_config = model.default_generation_config
        generation_config.do_sample = False

        image = PIL.Image.open(os.path.join(args.image_folder, instance["original_image"]))
        question = "Which point is closer to the camera, <mask> or <mask>?"
        box_a = get_bounding_box_from_point(instance["point_A"], wh=25)
        box_b = get_bounding_box_from_point(instance["point_B"], wh=25)

        # def flip_bounding_box(box, image_width):
        #     x1, y1, x2, y2 = box
        #     flipped_x1 = image_width - x2
        #     flipped_x2 = image_width - x1
        #     return [flipped_x1, y1, flipped_x2, y2]

        # # Flip the bounding boxes
        # box_a = flip_bounding_box(box_a, image.width)
        # box_b = flip_bounding_box(box_b, image.width)

        mask = Mask("bbox", [box_a + [image.height, image.width], box_b + [image.height, image.width]])
        response = model.generate_content([image, question, mask], generation_config=generation_config)

        region_0 = re.search(r"Region \[0\]", response)
        region_1 = re.search(r"Region \[1\]", response)

        if region_0 and region_1:
            if region_0.start() < region_1.start():
                prediction = 0
                pred_in_text = "(A)"
            else:
                prediction = 1
                pred_in_text = "(B)"
            print(f"[Warning]:  Contains both region: {response}")
        elif region_0:
            prediction = 0
            pred_in_text = "(A)"
        elif region_1:
            prediction = 1
            pred_in_text = "(B)"

        eval = int(prediction == instance["answer_index"])
        eval_list.append(eval)

        outputs_list[f"test_Relative_Depth_{idx+1}"] = pred_in_text
        idx += 1

    assert len(eval_list) == 124
    print(f"BLINK Depth Acc: {np.mean(eval_list)}")
    json.dump(outputs_list, open(answers_file, "w"), indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="runs/pretrain/svila-8b-rvila-compatible")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--image-folder",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/depth_raw/original_images/imgs",
    )
    parser.add_argument(
        "--question-file",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/depth_raw/original_images/perceptioneval_depth_test.json",
    )
    parser.add_argument(
        "--answers-file", type=str, default="runs/eval/svila-8b-rvila-compatible/blink_depth/answers.json"
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    eval_model(args)