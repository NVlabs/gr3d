import argparse
import copy
import json
import math
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import itertools
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from termcolor import colored
import llava
from llava import conversation as clib
from llava.media import Image, Points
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


def _scan2cap_question_modifier(text: str) -> str:
    text = text.replace("<coord>", "<mask>")
    return text.strip()


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


def _process_image(images, data_args) -> torch.Tensor:
    return process_images(images, data_args.image_processor, data_args)


def _process_xyz(xyzs, data_args) -> torch.Tensor:
    return process_xyzs(xyzs, data_args.image_processor, data_args)


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, data_path, data_args, image_processor, tokenizer, args):
        self.data_path = data_path
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

        # Load annotations
        questions = json.load(open(os.path.expanduser(data_path)))
        self.instances = get_chunk(questions, args.num_chunks, args.chunk_idx)

        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False

        self.video_processor = VideoProcessor(
            video_folder=args.video_folder,
            frame_sampling_strategy=args.frame_sampling_strategy,
        )

    def __getitem__(self, index):
        instance = self.instances[index]

        sam_file_path = (
            f"/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/SVILA-3D-Data/svila_processed/scan2cap_masks/{instance['id']}.npy"
        )
        if os.path.exists(sam_file_path):
            assert not self.enable_dynamic_res and not self.enable_dynamic_res_s2
            sam_masks = np.load(sam_file_path).astype(np.uint8)

            messages = [{"from": "human", "value": instance["conversations"][0]["value"]}]

            video_dict = self.video_processor.process_3d_video(
                instance["video"],
                force_sample=True,
                frames_upbound=self.data_args.num_video_frames,
            )

            # Extract media from the instance
            raw_medias = []
            raw_medias.append(Points(video_dict["world_coords_norm"]))
            for image_path in video_dict["frame_files"]:
                raw_medias.append(Image(image_path))

            # Remove media tokens from messages
            for message in messages:
                message["value"] = _remove_media_tokens(message["value"])

            messages[0]["value"] = _scan2cap_question_modifier(messages[0]["value"])
            messages[0]["value"] = raw_medias + [messages[0]["value"]]

            media = extract_media(messages, self.data_args)
            media_config = defaultdict(dict)

            # Process media
            if "image" in media:
                processed_images = process_images(media["image"], self.image_processor, self.data_args)
                block_lengths = [1] * processed_images.size(0)

            # Use sam instead
            crop_size = self.image_processor.size
            processed_masks = [
                torch.tensor(
                    cv2.resize(m, (crop_size["width"], crop_size["height"]), interpolation=cv2.INTER_NEAREST)[None]
                )
                for m in sam_masks
            ]

            # Overwrite block_lengths
            block_lengths = [np.sum(block_lengths)]

            if "points" in media:
                from llava.mm_utils import check_and_resize_pointmaps, normalize_list_of_coords, process_xyzs
                media["points"] = check_and_resize_pointmaps(media["points"], media["image"])
                media["points"] = normalize_list_of_coords(media["points"])
                processed_xyzs = process_xyzs(media["points"], self.image_processor, self.data_args).to(torch.bfloat16)
                media["points"] = [point for point in processed_xyzs]

            # if "pointmap_norm" in media:
            #     # pointmap_norm is for 3d pe, normed and re-aligned to match single image depth range/axis
            #     # scannet have diff res for rgb/depth
            #     media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])

            #     if self.enable_dynamic_res_s2:
            #         raise NotImplementedError
            #     elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
            #         processed_xyzs = dynamic_process_xyzs(media["pointmap_norm"], self.data_args)
            #     else:
            #         processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)

            media["image"] = [_image.bfloat16() for _image in processed_images]

            media["mask"] = [_masks.bfloat16() for _masks in processed_masks]
            # media_config["image"]["add_pe"] = [True] * processed_images.size(0)
            media_config["image"]["block_lengths"] = block_lengths
            # media.pop("pointmap", None)

            # media["xyz"] = [_xyzs.bfloat16() for _xyzs in processed_xyzs]
            # media.pop("pointmap_norm", None)

            input_ids = tokenize_conversation(messages, self.tokenizer, mm_use_bos_eos_tokens=True, unified_audio_encoder=False, add_generation_prompt=True).unsqueeze(0)

            instance.pop("box_input", None)

            return input_ids, media, media_config, instance

        else:
            instance.pop("box_input", None)
            return [], [], [], instance

    def __len__(self):
        return len(self.instances)


def eval_model(args):
    # Model
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    image_processor = model.vision_tower.image_processor
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    # Prepare data list
    eval_dataset = CustomDataset(args.question_file, model.config, image_processor, model.tokenizer, args)
    eval_dataset[0]
    data_loader = DataLoader(eval_dataset, batch_size=1, num_workers=4, shuffle=False)

    answer_all = []
    for input_ids, media, media_config, instance in tqdm(data_loader, total=len(data_loader)):

        if len(input_ids) > 0:

            # Set up the generation config
            generation_config = model.default_generation_config
            generation_config.do_sample = False

            # FIX: brutal way to uncollate
            media["image"] = [_image[0].cuda() for _image in media["image"]]
            media["points"] = [_points[0].cuda() for _points in media["points"]]
            media["mask"] = [_mask[0].cuda() for _mask in media["mask"]]

            output_ids = model.generate(
                input_ids=input_ids[0].cuda(),
                media=media,
                media_config=media_config,
                generation_config=generation_config,
                logits_processor=None,
            )

            response = model.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        else:
            response = ""

        print(colored(instance["conversations"][0]["value"], "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["conversations"][1]["value"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        answer_all.append(
            {
                "dataset": instance["metadata"]["dataset"][0],
                "sample_id": instance["id"].item(),
                "pred_response": response,
                "gt_response": instance["conversations"][1]["value"][0],
                "question_type": instance["metadata"]["question_type"][0],
                "scene": instance["video"][0],
            }
        )

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/scan2cap_output.json", "w") as f:
                json.dump(answer_all, f)
            print(f"Saved scan2cap_output.json to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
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
