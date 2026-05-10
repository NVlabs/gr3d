import argparse
import copy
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
from llava.media import Image, PointMap
from llava.mm_utils import (
    check_and_resize_pointmaps,
    dynamic_process_images_and_prompt,
    dynamic_process_xyzs,
    process_images,
    process_xyzs,
)
from llava.utils import disable_torch_init
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
# class CustomDataset(Dataset):
#     def __init__(self, data_path, data_args, image_processor, tokenizer, args):
#         self.data_path = data_path
#         self.data_args = data_args
#         self.image_processor = image_processor
#         self.tokenizer = tokenizer
#         self.args = args

#         # Load annotations
#         questions = json.load(open(os.path.expanduser(data_path)))
#         self.instances = get_chunk(questions, args.num_chunks, args.chunk_idx)

#         self.enable_dynamic_res = False
#         self.enable_dynamic_res_s2 = False

#         self.video_processor = VideoProcessor(
#             video_folder=args.video_folder,
#             frame_sampling_strategy=args.frame_sampling_strategy,
#         )

#     def __getitem__(self, index):
#         instance = self.instances[index]

#         question = instance["conversations"][0]["value"]
#         # SCANQA_PREFIX = "You have been given a video of a scene with multiple view points. Please answer the question from ScanQA:\n"
#         # SCANQA_POSTFIX = "\nAnswer the question briefly and concisely following the ScanQA format."

#         # question = question.replace("<image> ", "")
#         # question = question.replace(" Answer the question simply.", "")
#         # question = SCANQA_PREFIX + question + SCANQA_POSTFIX

#         messages = [{"from": "human", "value": question}]

#         video_dict = self.video_processor.process_3d_video(
#             instance["video"],
#             force_sample=True,
#             frames_upbound=self.data_args.num_video_frames,
#         )

#         # Extract media from the instance
#         raw_medias = []
#         for image_path in video_dict["frame_files"]:
#             raw_medias.append(Image(image_path))

#         # for world_coord in video_dict["world_coords"]:
#         #     raw_medias.append(PointMap(world_coord))

#         # for world_coord_norm in video_dict["world_coords_norm"]:
#         #     raw_medias.append(PointMapNorm(world_coord_norm))

#         # Remove media tokens from messages
#         for message in messages:
#             message["value"] = _remove_media_tokens(message["value"])

#         messages[0]["value"] = raw_medias + [messages[0]["value"]]

#         media = extract_media(messages, self.data_args)
#         media_config = defaultdict(dict)

#         # Process media
#         if "image" in media:
#             if self.enable_dynamic_res_s2:
#                 raise NotImplementedError
#             elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
#                 processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
#                     media["image"], messages[0]["value"], self.data_args
#                 )  # processed_images = (1,3,448,448)
#                 messages[0]["value"] = processed_prompt
#             else:
#                 processed_images = process_images(media["image"], self.image_processor, self.data_args)
#                 block_lengths = [1] * processed_images.size(0)

#         # if "pointmap_norm" in media:
#         #     # pointmap_norm is for 3d pe, normed and re-aligned to match single image depth range/axis
#         #     # scannet have diff res for rgb/depth
#         #     media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])

#         #     if self.enable_dynamic_res_s2:
#         #         raise NotImplementedError
#         #     elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
#         #         processed_xyzs = dynamic_process_xyzs(media["pointmap_norm"], self.data_args)
#         #     else:
#         #         processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)

#         # Overwrite block_lengths
#         block_lengths = [np.sum(block_lengths)]

#         media["image"] = [_image.bfloat16() for _image in processed_images]

#         # media["mask"] = [None] * processed_images.size(0)
#         # media_config["image"]["add_pe"] = [True] * processed_images.size(0)
#         media_config["image"]["block_lengths"] = block_lengths
#         # media.pop("pointmap", None)
#         media.pop("mask", None)

#         # media["xyz"] = [_xyzs.bfloat16() for _xyzs in processed_xyzs]
#         # media.pop("pointmap_norm", None)

#         input_ids = tokenize_conversation(messages, self.tokenizer, mm_use_bos_eos_tokens=True, unified_audio_encoder=False, add_generation_prompt=True).unsqueeze(0)

#         for key in instance:
#             if instance[key] is None:
#                 print(f"popping key: {key} from instance")
#                 instance.pop(key, None)

#         # print(instance)

#         return input_ids, media, media_config, instance

#     def __len__(self):
#         return len(self.instances)


def eval_model(args):
    # Model
    disable_torch_init()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    image_processor = model.vision_tower.image_processor
    # model.to(dtype=torch.bfloat16)

    # Prepare data list
    questions = json.load(open(os.path.expanduser(args.question_file)))
    instances = get_chunk(questions, args.num_chunks, args.chunk_idx)
    video_processor = VideoProcessor(
        video_folder=args.video_folder,
        frame_sampling_strategy=args.frame_sampling_strategy,
        enable_points_align=True,
    )

    # eval_dataset = CustomDataset(args.question_file, model.config, image_processor, model.tokenizer, args)
    # data_loader = DataLoader(eval_dataset, batch_size=1, num_workers=4, shuffle=False)

    # Prepare answer file
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    for instance in tqdm(instances, total=len(instances)):

        question = instance["conversations"][0]["value"]
        # SCANQA_PREFIX = "You have been given a video of a scene with multiple view points. Please answer the question from ScanQA:\n"
        # SCANQA_POSTFIX = "\nAnswer the question briefly and concisely following the ScanQA format."

        # question = question.replace("<image> ", "")
        # question = question.replace(" Answer the question simply.", "")
        # question = SCANQA_PREFIX + question + SCANQA_POSTFIX

        video_dict = video_processor.process_3d_video(
            instance["video"],
            force_sample=True,
            frames_upbound=32,
        )

        raw_medias = []
        for image_path in video_dict["frame_files"]:
            raw_medias.append(Image(image_path))

        raw_medias.append(question)

        # Set up the generation config
        generation_config = model.default_generation_config
        generation_config.do_sample = False

        response = model.generate_content(raw_medias, generation_config=generation_config, use_depth=False)

        print(response)

        ans_file.write(
            json.dumps(
                {
                    "dataset": instance["metadata"]["dataset"],
                    "sample_id": instance["id"],
                    "pred_response": response,
                    "gt_response": instance["conversations"][1]["value"],
                    "model_id": args.model_path,
                    "question_type": instance["metadata"]["question_type"],
                    "scene": instance["video"],
                }
            )
            + "\n"
        )
        ans_file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="")
    parser.add_argument("--answers-file", type=str, default="")
    parser.add_argument("--frame-sampling-strategy", type=str, default="uniform")
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    args = parser.parse_args()

    eval_model(args)
