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



def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]



# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, data_list, image_folder, dataset_name, prompt_type, data_args, image_processor, tokenizer, args):
        self.data_list = data_list
        self.image_folder = image_folder
        self.dataset_name = dataset_name
        self.prompt_type = prompt_type
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

    def __getitem__(self, index):
        line = self.data_list[index]
        line["image_hw"] = (line["image_info"]["height"], line["image_info"]["width"])

        assert len(line["bbox"]) == 1, "obo only support 1 bbox"

        num_reg = len(line["bbox"])
        question = random.choice(prompts)
        if num_reg == 1:
            pass
        else:
            question_chunk = question.split("<mask>")
            mask_tokens = ",".join([" <mask>"] * (num_reg - 1)) + " and <mask>"
            question = question_chunk[0] + mask_tokens + question_chunk[1]

        if self.dataset_name == "coco":
            line["question"] = question + " Answer the question using a single word or phrase from COCO-80 categories."
        else:
            line["question"] = question + " Answer the question using a single word or phrase from LVIS categories."

        image_file = os.path.join(args.image_dir, line["image"])
        pil_image = PIL.Image.open(image_file).convert("RGB")

        # Form conversation
        prompt = [Image(pil_image)]
        for _mask in line[args.prompt_type]:
            prompt.append(Mask(args.prompt_type, [_mask]))
        prompt.append(line["question"])

        # Process media
        media = extract_media(conversation, self.data_args, draft=True)

        media_config = defaultdict(dict)
        for name in ["image", "mask"]:
            if name == "image":
                if self.data_args.image_aspect_ratio == "dynamic_s2":
                    raise NotImplementedError
                elif self.data_args.image_aspect_ratio == "dynamic":
                    self.data_args.image_processor = self.image_processor
                    processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
                        [pil_image], conversation[0]["value"], self.data_args
                    )
                    conversation[0]["value"] = processed_prompt
                else:
                    processed_images = process_images([pil_image], self.image_processor, self.data_args)
                    block_lengths = [1] * processed_images.size(0)
                media[name] = [_image.bfloat16() for _image in processed_images]
            elif name == "mask":
                if self.data_args.image_aspect_ratio == "dynamic_s2":
                    raise NotImplementedError
                elif self.data_args.image_aspect_ratio == "dynamic":
                    processed_masks = dynamic_process_masks(media["mask"], line["image_hw"], self.data_args)
                else:
                    processed_masks = process_masks(
                        media["mask"], line["image_hw"], self.image_processor, self.data_args
                    )
                media[name] = [_mask if _mask is not None else _mask for _mask in processed_masks]
            else:
                raise ValueError(f"Unsupported media type: {name}")

        media_config["image"]["block_lengths"] = block_lengths
        input_ids = tokenize_conversation(conversation, self.tokenizer, add_generation_prompt=True, ).unsqueeze(0)

        return input_ids, media, media_config, line

    def __len__(self):
        return len(self.data_list)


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

        # Form conversation
        contents = [pil_image]
        for _mask in line[args.prompt_type]:
            _mask.extend([line["image_info"]["height"], line["image_info"]["width"]])
            contents.append(Mask(args.prompt_type, [_mask]))
        contents.append(line["question"])
        response = model.generate_content(contents, generation_config=generation_config)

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