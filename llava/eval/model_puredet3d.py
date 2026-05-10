import argparse
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np
import PIL
import torch
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
import sys
import random
import termcolor

import llava
from llava import conversation as clib
from llava.eval.ovmono3d_utils.eval_utils import (
    generate_data_dict,
    get_cuboid_verts_faces,
    project_3d_to_2d,
    visualize_answer,
    computeiou,
)
from llava.media import Image, Mask
from llava.utils import distributed as dist
from llava.utils import io

sys.path.append("/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/ovmono3d")
from cubercnn import util

from typing import List, Dict, Tuple


def parse_2d3d_boxes(text: str, image_width, image_height, K) -> List[Dict]:
    """
    Parse multiple 2D <box>**Image-X**[x1,y1,x2,y2]</box> (normalized) and
    multiple <3d_box center=".." dimensions=".." rotation=".." alt="..">label</3d_box>
    entries from `text`, pair them in order, and return a list of dicts.

    Args:
        text: The input string containing 2D and 3D box tags.
        image_size: (width, height) of the image for absolute pixel conversion.

    Returns:
        A list of dicts, each containing:
            - 'label': str
            - 'image_tag': str (e.g., "Image-1")
            - 'box2d_norm_xyxy': [float, float, float, float]
            - 'box2d_abs_xywh': [int, int, int, int]  # pixel ints
            - 'box3d_center_xyz': [float, float, float]
            - 'box3d_dimensions_xyz': [float, float, float]  # reordered to x,y,z (matches your prior [2::-1])
            - 'box3d_rotation_euler_deg': [float, float, float]
            - 'alt': str
    Raises:
        ValueError if the number of 2D and 3D boxes differs or if parsing fails.
    """
    W, H = image_width, image_height

    # --- 1) Parse all 2D boxes (normalized xyxy) ---
    # Captures: image tag (e.g., "Image-1") and the comma-separated coords inside [ ... ]
    pattern_2d = r"<box>\*\*([^*]+)\*\*\[(.*?)\]</box>"
    twod_matches = re.findall(pattern_2d, text)
    if not twod_matches:
        pass
    else:
        twod_list = []
        for img_tag, coord_str in twod_matches:
            nums = [float(x.strip()) for x in coord_str.split(",")]
            if len(nums) != 4:
                raise ValueError(f"2D box must have 4 numbers, got: {coord_str}")
            x1n, yn1, x2n, y2n = nums

            # clamp to [0,1] just in case
            x1n = max(0.0, min(1.0, x1n))
            yn1 = max(0.0, min(1.0, yn1))
            x2n = max(0.0, min(1.0, x2n))
            y2n = max(0.0, min(1.0, y2n))

            # convert to absolute xywh in pixels
            x1 = x1n * W
            y1 = yn1 * H
            x2 = x2n * W
            y2 = y2n * H
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)

            # round to ints
            box2d_abs_xywh = [int(round(x1)), int(round(y1)), int(round(w)), int(round(h))]
            box2d_abs_xyxy = [x1, y1, x2, y2]
            box2d_norm_xyxy = [x1n, yn1, x2n, y2n]

            twod_list.append(
                {
                    "image_tag": img_tag,
                    "box2d_norm_xyxy": box2d_norm_xyxy,
                    "box2d_abs_xyxy": box2d_abs_xyxy,
                    "box2d_abs_xywh": box2d_abs_xywh,
                }
            )

    # --- 2) Parse all 3D boxes ---
    pattern_3d = (
        r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
    )
    threed_matches = re.findall(pattern_3d, text)
    if not threed_matches:
        raise ValueError("No 3D <3d_box> entries found.")

    threed_list = []
    for center_str, dim_str, rot_str, alt, label in threed_matches:
        center = [float(x.strip()) for x in center_str.split(",")]
        if len(center) != 3:
            raise ValueError(f"3D center must have 3 numbers, got: {center_str}")

        dims_raw = [float(x.strip()) for x in dim_str.split(",")]
        if len(dims_raw) != 3:
            raise ValueError(f"3D dimensions must have 3 numbers, got: {dim_str}")

        # Match your previous behavior: reverse order to x,y,z
        # (previous code: [float(x) for x in dim_str.split(",")][2::-1])
        dims_xyz = dims_raw[2::-1]
        box_3d = center + dims_xyz

        rot_euler_deg = [float(x.strip()) for x in rot_str.split(",")]
        if len(rot_euler_deg) != 3:
            raise ValueError(f"3D rotation must have 3 numbers, got: {rot_str}")

        box_rot_mat = SR.from_euler("xyz", rot_euler_deg, degrees=True).as_matrix()
        box_corners, box_faces = get_cuboid_verts_faces(box_3d, box_rot_mat)
        box_corners = box_corners.cpu().numpy().tolist()
        center_2D_x, center_2D_y = project_3d_to_2d(
            center[0], center[1], center[2], np.array(K)
        )

        # get the 2d bbox corners through cubercnn format (whl)
        box2d_xyxy, _, _ = util.convert_3d_box_to_2d(K, box_3d, box_rot_mat, image_width, image_height, XYWH=False)
        box2d_xyxy = box2d_xyxy.cpu().numpy().tolist()
        # get the 2d bbox corners through cubercnn format (whl)
        box2d_xywh, _, _ = util.convert_3d_box_to_2d(K, box_3d, box_rot_mat, image_width, image_height, XYWH=True)
        box2d_xywh = box2d_xywh.cpu().numpy().tolist()
        box2d_norm_xyxy = [box2d_xyxy[0] / image_width, box2d_xyxy[1] / image_height, box2d_xyxy[2] / image_width, box2d_xyxy[3] / image_height]

        threed_list.append(
            {
                "box2d_abs_xyxy": box2d_xyxy,
                "box2d_abs_xywh": box2d_xywh,
                "box2d_norm_xyxy": box2d_norm_xyxy,
                "box3d": box_3d,
                "box3d_center_xyz": center,
                "box3d_dimensions_xyz": dims_xyz,
                "box3d_rotation_euler_deg": rot_euler_deg,
                "box3d_rotation_mat": box_rot_mat,
                "box3d_corners": box_corners,
                "box3d_center_2d": [center_2D_x, center_2D_y],
                "alt": alt,
                "label": label,
            }
        )

    # # --- 3) Pair counts & merge ---
    # if len(twod_list) != len(threed_list):
    #     raise ValueError(f"Count mismatch: {len(twod_list)} x 2D boxes vs {len(threed_list)} x 3D boxes.")

    paired = []
    for three in threed_list:
        merged = {
            "label": three["label"],
            "alt": three["alt"],
            "box2d_norm_xyxy": three["box2d_norm_xyxy"],
            "box2d_abs_xywh": three["box2d_abs_xywh"],
            "box2d_abs_xyxy": three["box2d_abs_xyxy"],
            "box3d": three["box3d"],
            "box3d_center_xyz": three["box3d_center_xyz"],
            "box3d_dimensions_xyz": three["box3d_dimensions_xyz"],
            "box3d_rotation_euler_deg": three["box3d_rotation_euler_deg"],
            "box3d_rotation_mat": three["box3d_rotation_mat"],
            "box3d_corners": three["box3d_corners"],
            "box3d_center_2d": three["box3d_center_2d"],
        }
        paired.append(merged)

    return paired


def contract_box(expanded_box: list, scale: float = 0.1, image_size: tuple = None) -> list:
    x1, y1, x2, y2 = map(float, expanded_box)
    w = x2 - x1
    h = y2 - y1

    # shrink based on expansion ratio
    dx = w * scale / (1 + 2 * scale)
    dy = h * scale / (1 + 2 * scale)

    x1_con = x1 + dx
    y1_con = y1 + dy
    x2_con = x2 - dx
    y2_con = y2 - dy

    if image_size is not None:
        H, W = image_size
        x1_con = max(0, min(W, x1_con))
        x2_con = max(0, min(W, x2_con))
        y1_con = max(0, min(H, y1_con))
        y2_con = max(0, min(H, y2_con))

    return [int(round(x1_con)), int(round(y1_con)),
            int(round(x2_con)), int(round(y2_con))]

def normalize_bbox(bbox, image_height, image_width):
    x1, y1, x2, y2 = bbox
    x1 = x1 / image_width
    y1 = y1 / image_height
    x2 = x2 / image_width
    y2 = y2 / image_height
    return [x1, y1, x2, y2]

def denormalize_bbox(bbox, image_height, image_width):
    x1, y1, x2, y2 = bbox
    x1 = x1 * image_width
    y1 = y1 * image_height
    x2 = x2 * image_width
    y2 = y2 * image_height
    return [x1, y1, x2, y2]


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Prepare data dict
    print(f"Generating data dict for {args.oracle_2d}-{args.mode}-{args.dataset}")
    data_dict = generate_data_dict(args.omni3d_dataset_path, args.dataset, args.oracle_2d, args.mode, group_by_category=True)

    for dataset in data_dict.keys():
        answer_all = []
        # data_dict[dataset] = data_dict[dataset][:10]
        instances = data_dict[dataset][global_rank::world_size]
        for instance in tqdm(instances, total=len(instances), disable=global_rank != 0):
            image = PIL.Image.open(instance["image_path"])
            image_path = instance["image_path"]

            # try to load the response from the cache
            cache_path = os.path.join(args.output_dir, "cache", f"{dataset}-{instance['cache_id']}.txt")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if os.path.exists(cache_path):
                response = io.load(cache_path)
                termcolor.cprint(f"Loading response from {cache_path}: {response}", "green")
            else:
                question = f"Detect the 3D bounding box of {instance['category_name']}."
                # instance["bbox2D"] = contract_box(instance["bbox2D"], scale=0.1, image_size=(image.height, image.width))
                # normalized_bbox = normalize_bbox(instance["bbox2D"], image.height, image.width)
                # mask = Mask("bbox", [normalized_bbox])
                # image_content = Image(path=image_path, K=instance["K"])
                image_content = Image(path=image_path)
                # image_content = Image(path=image_path)
                response = model.generate_content(
                    [image_content, question],
                    generation_config=generation_config,
                    streaming_cot=False,
                    append_cot_prefix=False,
                    cot_return_full_output=False,
                )
                print(response)
                termcolor.cprint(f"Saving response to {cache_path}: {response}", "blue")
                io.save(cache_path, response)

            try:
                parsed_boxes = parse_2d3d_boxes(response.strip(), image.width, image.height, instance["K"])
                for pred_box in parsed_boxes:

                    answer = {}
                    answer["instance_info"] = {
                        "image_id": instance["image_id"],
                        "category_id": instance["category_id"],
                        "bbox": pred_box["box2d_abs_xywh"],  # x, y, w, h
                        "bbox2D": pred_box["box2d_abs_xyxy"],  # x1, y1, x2, y2
                        "score": 1.0,
                        "category_name": instance["category_name"],
                        "bbox3D": pred_box["box3d_corners"],
                        "depth": pred_box["box3d_center_xyz"][-1],
                        "center_cam": pred_box["box3d_center_xyz"],
                        "dimensions": pred_box["box3d_dimensions_xyz"],
                        "pose": pred_box["box3d_rotation_mat"].tolist(),
                        "center_2d": pred_box["box3d_center_2d"],
                        "R": pred_box["box3d_rotation_mat"].tolist(),
                        # "iou": iou.item(),
                        # "ap": ap,
                    }
                    answer["image_info"] = {
                        "image_id": instance["image_id"],
                        "image_path": instance["image_path"],
                        "dataset_name": instance["dataset_name"],
                        "width": image.width,
                        "height": image.height,
                        "K": instance["K"],
                    }
                    answer_all.append(answer)

            except Exception as e:
                termcolor.cprint(f"Error parsing response for instance {instance['cache_id']}, {response}, {e}", "red")
                pass

        if dist.size() > 1:
            answer_all = dist.all_gather(answer_all)
            if not dist.is_main():
                continue
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))
            grouped = defaultdict(lambda: {"image_info": None, "instances": []})

            for item in answer_all:
                img_id = item["image_info"]["image_id"]
                if grouped[img_id]["image_info"] is None:
                    grouped[img_id]["image_info"] = item["image_info"]
                grouped[img_id]["instances"].append(item["instance_info"])

            # Step 2: Reformat into a list
            new_answer_all = []
            for vis_idx, group in enumerate(grouped.values()):
                merged = group["image_info"].copy()
                merged["instances"] = group["instances"]
                new_answer_all.append(merged)
                if vis_idx <= 600:
                    visualize_answer(merged, args.output_dir)
                    # dump the image_path and K together to a text file
                    info_path = os.path.join(
                        args.output_dir, "visualize", merged["dataset_name"], f"{merged['image_id']}.txt"
                    )
                    with open(info_path, "w") as f:
                        f.write(f"{merged['image_path']}\n")
                        f.write(f"{merged['K']}\n")
                    # dump merge object info to a json file
                    with open(os.path.join(args.output_dir, "visualize", merged["dataset_name"], f"{merged['image_id']}.json"), "w") as f:
                        json.dump(merged["instances"], f)

            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(os.path.dirname(output_dir), exist_ok=True)
            torch.save(new_answer_all, f"{output_dir}/{dataset}.pth")
            print(f"Saved to {output_dir}/{dataset}.pth")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/train/rvila-dev-Apr13-all",
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--omni3d-dataset-path",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/omni3d/datasets/",
    )
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/eval/rvila-dev-Apr13-all/ovmono3d",
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dataset", type=str, default="coco")
    parser.add_argument("--prompt_type", type=str, default="bbox")
    parser.add_argument("--oracle-2d", type=str, default="gdino", choices=["gt", "gdino", "cube"])
    parser.add_argument("--mode", type=str, default="base", choices=["base", "novel", "all"])
    args = parser.parse_args()

    eval_model(args)
