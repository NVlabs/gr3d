import argparse
import copy
import json
import math
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import PIL
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import time

import llava
from llava import conversation as clib
from llava.media import Image, Mask
from llava.mm_utils import (
    dynamic_process_images_and_prompt,
    dynamic_process_masks,
    process_images,
    process_masks,
)
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation

prompts = [
    "Identify the object or feature present in the region denoted by <mask>.",
    "What category best describes the area represented by <mask>?",
    "Describe the content of the image section highlighted by <mask>.",
    "Can you specify the type of object or landscape within the bounds of <mask>?",
    "Which of the following categories best fits the region marked by <mask>? Provide your answer.",
    "What can you discern from the area indicated by <mask> in the image?",
    "Categorize the visual element within the area designated by <mask>.",
    "Give a brief description of the item or scene captured in the segment marked by <mask>.",
    "Which classification would you assign to the visual content found at <mask>?",
    "Determine and describe the primary subject located within <mask>.",
    "How would you label the section of the image encompassed by <mask>?",
    "Assess and classify the feature present within the confines of <mask>.",
    "If you were to tag the section indicated by <mask>, what tag would you use?",
    "What stands out to you in the region demarcated by <mask>? Please classify it.",
    "Evaluate the content of the image portion pinpointed by <mask> and provide its category.",
]


def keepit(ann):
    try:
        keep = ann["iscrowd"] == 0
        return keep
    except:
        return True


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def generate_data_list(annotations):
    from pycocotools.coco import COCO

    coco = COCO(annotations)
    ids = list(sorted(coco.imgs.keys()))

    cid2name = {}
    for _, v in coco.cats.items():
        cid = v["id"]
        cname = v["name"]
        cid2name[cid] = cname.lower()

    data_list = []
    for _id in ids:
        data = {}
        img_info = coco.loadImgs(_id)[0]
        filename = img_info["coco_url"].split("/")[-1]
        dirname = img_info["coco_url"].split("/")[-2]
        image = os.path.join("coco", dirname, filename)
        data["image"] = image
        data["image_info"] = {"height": img_info["height"], "width": img_info["width"]}
        data["image_id"] = img_info["id"]

        anns = coco.loadAnns(coco.getAnnIds(_id))
        anns = copy.deepcopy(anns)
        anns = list(filter(keepit, anns))

        _data_list = [copy.deepcopy(data) for ann in anns]

        for _i, ann in enumerate(anns):
            box = copy.deepcopy(ann["bbox"])
            box[2] += box[0]
            box[3] += box[1]
            segmentation = copy.deepcopy(ann["segmentation"])
            _data_list[_i]["bbox"] = [box]
            _data_list[_i]["segmentation"] = [segmentation]

            cid = ann["category_id"]
            category_name = cid2name[cid]
            _data_list[_i]["category_name"] = category_name
            _data_list[_i]["score"] = 1.0

        if len(_data_list) == 0:
            continue

        data_list += _data_list
    return data_list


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

    # Prepare COCO data list
    data_list = generate_data_list(args.question_file)
    data_list = data_list[global_rank::world_size]

    # Prepare answer file
    answers_file = os.path.expanduser(os.path.join(args.output_folder, f"{global_rank}.jsonl"))
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    for line in tqdm(data_list, total=len(data_list)):
        assert len(line["bbox"]) == 1, "obo only support 1 bbox"
        num_reg = len(line["bbox"])
        question = random.choice(prompts)
        if num_reg == 1:
            pass
        else:
            question_chunk = question.split("<mask>")
            mask_tokens = ",".join([" <mask>"] * (num_reg - 1)) + " and <mask>"
            question = question_chunk[0] + mask_tokens + question_chunk[1]

        if args.dataset == "coco":
            line["question"] = question + " Answer the question using a single word or phrase from COCO-80 categories."
        else:
            line["question"] = question + " Answer the question using a single word or phrase from LVIS categories."

        image_file = os.path.join(args.image_dir, line["image"])
        pil_image = PIL.Image.open(image_file).convert("RGB")
        pil_image = pil_image.resize((1024, 256))

        # Form conversation
        contents = [Image(pil_image)]
        for _mask in line[args.prompt_type]:
            # _mask.extend([line["image_info"]["height"], line["image_info"]["width"]])
            contents.append(Mask(args.prompt_type, [_mask]))
        contents.append(line["question"])
        start_time = time.time()
        response = model.generate_content(contents, generation_config=generation_config)
        end_time = time.time()
        # print(f"Generation time: {end_time - start_time}")
        print(f"GT: {line['category_name']} response: {response}")

        ans_file.write(
            json.dumps(
                {
                    "question_id": line["image"],
                    "text": response,
                    "gt_name": line["category_name"],
                    "score": line["score"],
                    "bbox": [t for t in line["bbox"]],
                    "image_id": line["image_id"],
                    "model_id": args.model_path,
                    "metadata": {},
                }
            )
            + "\n"
        )
        ans_file.flush()

    ans_file.close()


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
        default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/coco_cls/instances_val2017.json",
    )
    parser.add_argument(
        "--image-dir", type=str, default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data"
    )
    parser.add_argument("--output-folder", type=str, default="./answer.jsonl")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dataset", type=str, default="coco")
    parser.add_argument("--prompt_type", type=str, default="bbox")
    parser.add_argument("--dtype", type=str, default="torch.bfloat16")
    args = parser.parse_args()

    eval_model(args)
