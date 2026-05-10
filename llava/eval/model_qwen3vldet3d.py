import argparse
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np
import base64
import PIL
import torch
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
import sys
import random
import termcolor
from openai import OpenAI
import math
import requests
import time

import llava
import cv2
import matplotlib.pyplot as plt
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

sys.path.append("/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/ovmono3d")
from cubercnn import util, vis


prompt_3dod = """
Here are the detailed camera parameters for the image.
Camera intrinsic parameters: Horizontal fov, hfov={hfov:.2f}, and vertical fov, vfov={vfov:.2f}. Image width={image_width} and height={image_height}. We do not consider distortion parameters here. 
Camera coordinate: X-axis points rightward, Y-axis points downward, and Z-axis points forward. The origin point is the camera location.
We take the camera coordinate system as the world coordinate system.

3D bounding box format: [x_center, y_center, z_center, x_size, y_size, z_size, pitch, yaw, roll]
* x_center, y_center, z_center: the center of the object in the camera coordinate, in meters. z_center is the depth of the object in space.
* x_size, y_size, z_size: The dimensions of the object along the ( XYZ ) axes, in meters, when the rotation angles are zero.
* pitch, yaw, roll: Euler angles representing rotations around the X, Y, and Z axes, respectively. Each angle is normalized to the range of (-1, 1) and is multiplied by 180 to convert it into degrees.

Output a json list where each entry contains the object name in "label" and its 3D bounding box in "bbox_3d"
{question}
""".strip()


def wait_for_vllm_server(base_url: str, timeout: int = 120, interval: float = 2.0) -> bool:
    """
    Poll the vllm/OpenAI-compatible server until it responds on /v1/models
    or until timeout (seconds). Returns True if reachable, else False.
    """
    deadline = time.time() + timeout
    models_url = base_url.rstrip("/") + "/models"
    while time.time() < deadline:
        try:
            resp = requests.get(models_url, timeout=5)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(interval)
    return False


def fovs_from_intrinsics(fx, fy, width, height, degrees=True):
    hfov = 2 * math.atan(width / (2*fx))
    vfov = 2 * math.atan(height / (2*fy))
    if degrees:
        hfov *= 180/math.pi
        vfov *= 180/math.pi
    return hfov, vfov


def draw_3dbboxes(image_path, cam_params, bbox_3d_list, color=None, save_path="./qwen3vl_sanity.png"):
    """Draw multiple 3D bounding boxes on the same image and return matplotlib figure"""
    # Read image
    annotated_image = cv2.imread(image_path)
    if annotated_image is None:
        print(f"Error reading image: {image_path}")
        return None

    edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]

    # Draw 3D box for each bbox
    for bbox_data in bbox_3d_list:
        # Extract bbox_3d from the dictionary
        if isinstance(bbox_data, dict) and "bbox_3d" in bbox_data:
            bbox_3d = bbox_data["bbox_3d"]
        else:
            bbox_3d = bbox_data

        # Convert angles multiplied by 180 to degrees
        bbox_3d = list(bbox_3d)  # Convert to list for modification
        bbox_3d[-3:] = [_x * 180 for _x in bbox_3d[-3:]]
        bbox_2d = get_image_corners(bbox_3d, cam_params)

        if len(bbox_2d) >= 8:
            # Generate random color for each box
            box_color = [random.randint(0, 255) for _ in range(3)]
            for start, end in edges:
                try:
                    pt1 = tuple([int(_pt) for _pt in bbox_2d[start]])
                    pt2 = tuple([int(_pt) for _pt in bbox_2d[end]])
                    cv2.line(annotated_image, pt1, pt2, box_color, 2)
                except:
                    continue

    # Convert BGR to RGB for matplotlib
    annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

    # Create matplotlib figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(annotated_image_rgb)
    ax.axis("off")

    plt.savefig(save_path)
    plt.close()

    return fig


def parse_bbox_3d_from_text(text: str) -> list:
    """
    Parse 3D bounding box information from assistant response.

    Args:
        text: Assistant response text containing JSON with bbox_3d information

    Returns:
        List of dictionaries containing bbox_3d data
    """
    try:
        # Find JSON content
        if "```json" in text:
            start_idx = text.find("```json")
            end_idx = text.find("```", start_idx + 7)
            if end_idx != -1:
                json_str = text[start_idx + 7 : end_idx].strip()
            else:
                json_str = text[start_idx + 7 :].strip()
        else:
            # Find first [ and last ]
            start_idx = text.find("[")
            end_idx = text.rfind("]")
            if start_idx != -1 and end_idx != -1:
                json_str = text[start_idx : end_idx + 1]
            else:
                return []

        # Parse JSON
        bbox_data = json.loads(json_str)

        # Normalize to list format
        if isinstance(bbox_data, list):
            return bbox_data
        elif isinstance(bbox_data, dict):
            return [bbox_data]
        else:
            return []

    except (json.JSONDecodeError, IndexError, KeyError):
        return []


def get_image_corners(point, cam_params):
    """Convert 3D bounding box to 2D image coordinates"""
    x, y, z, x_size, y_size, z_size, pitch, yaw, roll = point
    hx, hy, hz = x_size / 2, y_size / 2, z_size / 2
    local_corners = [
        [hx, hy, hz],
        [hx, hy, -hz],
        [hx, -hy, hz],
        [hx, -hy, -hz],
        [-hx, hy, hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [-hx, -hy, -hz],
    ]

    def rotate_xyz(_point, _pitch, _yaw, _roll):
        x0, y0, z0 = _point
        x1 = x0
        y1 = y0 * math.cos(_pitch) - z0 * math.sin(_pitch)
        z1 = y0 * math.sin(_pitch) + z0 * math.cos(_pitch)

        x2 = x1 * math.cos(_yaw) + z1 * math.sin(_yaw)
        y2 = y1
        z2 = -x1 * math.sin(_yaw) + z1 * math.cos(_yaw)

        x3 = x2 * math.cos(_roll) - y2 * math.sin(_roll)
        y3 = x2 * math.sin(_roll) + y2 * math.cos(_roll)
        z3 = z2

        return [x3, y3, z3]

    img_corners = []
    for corner in local_corners:
        rotated = rotate_xyz(corner, np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll))
        X, Y, Z = rotated[0] + x, rotated[1] + y, rotated[2] + z
        if Z > 0:
            x_2d = cam_params["fx"] * (X / Z) + cam_params["cx"]
            y_2d = cam_params["fy"] * (Y / Z) + cam_params["cy"]
            img_corners.append([x_2d, y_2d])

    return img_corners


def convert_3dbbox(point, cam_params):
    """Convert 3D bounding box to 2D image coordinates"""
    x, y, z, x_size, y_size, z_size, pitch, yaw, roll = point
    hx, hy, hz = x_size / 2, y_size / 2, z_size / 2
    local_corners = [
        [hx, hy, hz],
        [hx, hy, -hz],
        [hx, -hy, hz],
        [hx, -hy, -hz],
        [-hx, hy, hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [-hx, -hy, -hz],
    ]

    def rotate_xyz(_point, _pitch, _yaw, _roll):
        x0, y0, z0 = _point
        x1 = x0
        y1 = y0 * math.cos(_pitch) - z0 * math.sin(_pitch)
        z1 = y0 * math.sin(_pitch) + z0 * math.cos(_pitch)

        x2 = x1 * math.cos(_yaw) + z1 * math.sin(_yaw)
        y2 = y1
        z2 = -x1 * math.sin(_yaw) + z1 * math.cos(_yaw)

        x3 = x2 * math.cos(_roll) - y2 * math.sin(_roll)
        y3 = x2 * math.sin(_roll) + y2 * math.cos(_roll)
        z3 = z2

        return [x3, y3, z3]

    img_corners = []
    box3d_corners = []
    for corner in local_corners:
        rotated = rotate_xyz(corner, np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll))
        X, Y, Z = rotated[0] + x, rotated[1] + y, rotated[2] + z
        box3d_corners.append([X, Y, Z])
        if Z > 0:
            x_2d = cam_params["fx"] * (X / Z) + cam_params["cx"]
            y_2d = cam_params["fy"] * (Y / Z) + cam_params["cy"]
            img_corners.append([x_2d, y_2d])

    # get 2d projected bbox by min/max of img_corners
    x_min, y_min = min(img_corners, key=lambda x: x[0])[0], min(img_corners, key=lambda x: x[1])[1]
    x_max, y_max = max(img_corners, key=lambda x: x[0])[0], max(img_corners, key=lambda x: x[1])[1]

    xs = [p[0] for p in img_corners]
    ys = [p[1] for p in img_corners]

    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)

    bbox2d_xyxy = [x_min, y_min, x_max, y_max]
    bbox2d_xywh = [x_min, y_min, x_max - x_min, y_max - y_min]

    return box3d_corners, bbox2d_xyxy, bbox2d_xywh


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


def read_byte(path):
    with open(path, "rb") as f:
        result = base64.b64encode(f.read()).decode("utf-8")
    return result


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    """
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)
    """
    # port is 8000+current rank
    port = 8000 + global_rank
    print(f"Using port: {port}")
    # client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{port}/v1", timeout=3600)
    ok = wait_for_vllm_server(base_url=f"http://localhost:{port}/v1", timeout=36000, interval=2)

    if ok:
        try:
            client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{port}/v1", timeout=36000)
            # sanity check to ensure client truly works
            print("LLM server is ready. Proceeding with LLM processing.")
        except Exception as e:
            print(f"Could not initialize OpenAI client {e}")
            client = None
    else:
        print("Timed out waiting for LLM server.")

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

                if "VST" in args.model_path:
                    vfov, hfov = fovs_from_intrinsics(instance["K"][0][0], instance["K"][1][1], image.width, image.height)
                    question = f"Detect the 3D bounding boxes of {instance['category_name']}"
                    prompt = prompt_3dod.format(
                        hfov=int(hfov),
                        vfov=int(vfov),
                        image_width=image.width,
                        image_height=image.height,
                        question=question,
                    )
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{read_byte(image_path)}"},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]
                    response = (
                        client.chat.completions.create(model="qwen3vl", messages=messages).choices[0].message.content
                    )

                else:
                    # qwen3vl
                    question = (
                        f"Locate the {instance['category_name']} in the provided image and output their "
                        "positions and dimensions using 3D bounding boxes. The results must be in the JSON "
                        "format: `[{\"bbox_3d\":[x_center, y_center, z_center, x_size, y_size, z_size, "
                        "roll, pitch, yaw], \"label\": \"category\"}]`."
                    )  
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{read_byte(image_path)}"
                                    },
                                },
                                {"type": "text", "text": question}
                            ]
                        }
                    ]

                    response = client.chat.completions.create(
                        model="qwen3vl",
                        messages=messages
                    ).choices[0].message.content

                print(response)
                termcolor.cprint(f"Saving response to {cache_path}: {response}", "blue")
                io.save(cache_path, response)

            try:
                bbox_3d_results = parse_bbox_3d_from_text(response)

                # cam_params = {
                #     "fx": instance["K"][0][0],
                #     "fy": instance["K"][1][1],
                #     "cx": instance["K"][0][2],
                #     "cy": instance["K"][1][2],
                # }
                # draw_3dbboxes(image_path, cam_params, bbox_3d_results)

                for pred_box in bbox_3d_results:
                    cam_params = {"fx": instance["K"][0][0], "fy": instance["K"][1][1], "cx": instance["K"][0][2], "cy": instance["K"][1][2]}
                    local_corners, bbox2d_xyxy, bbox2d_xywh = convert_3dbbox(pred_box["bbox_3d"], cam_params)
                    center = pred_box["bbox_3d"][:3]
                    dimensions = pred_box["bbox_3d"][3:6][2::-1]
                    rotation = pred_box["bbox_3d"][6:9]
                    rotation = [_x * 180 for _x in rotation]
                    rotation_mat = SR.from_euler("xyz", rotation, degrees=True).as_matrix()
                    bbox2d_center = [(bbox2d_xyxy[0] + bbox2d_xyxy[2]) / 2, (bbox2d_xyxy[1] + bbox2d_xyxy[3]) / 2]

                    cubercnn_bbox3D = center + dimensions
                    bbox2d_xyxy, _, _ = util.convert_3d_box_to_2d(
                        np.array(instance["K"]), cubercnn_bbox3D, rotation_mat, image.width, image.height, XYWH=False
                    )
                    bbox2d_xyxy = bbox2d_xyxy.cpu().numpy().tolist()
                    bbox2d_xywh, _, _ = util.convert_3d_box_to_2d(
                        np.array(instance["K"]), cubercnn_bbox3D, rotation_mat, image.width, image.height, XYWH=True
                    )
                    bbox2d_xywh = bbox2d_xywh.cpu().numpy().tolist()

                    answer = {}
                    answer["instance_info"] = {
                        "image_id": instance["image_id"],
                        "category_id": instance["category_id"],
                        "bbox": bbox2d_xywh,  # x, y, w, h
                        "bbox2D": bbox2d_xyxy,  # x1, y1, x2, y2
                        "score": 1.0,
                        "category_name": instance["category_name"],
                        "bbox3D": local_corners,
                        "depth": center[-1],
                        "center_cam": center,
                        "dimensions": dimensions,
                        "pose": rotation_mat.tolist(),
                        "center_2d": bbox2d_center,
                        "R": rotation_mat.tolist(),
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
                if vis_idx <= 50:
                    visualize_answer(merged, args.output_dir)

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
