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
import time

from geocalib import GeoCalib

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

    geocalib_model = GeoCalib().to(devices[0])

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Prepare data dict
    print(f"Generating data dict for {args.oracle_2d}-{args.mode}-{args.dataset}")
    data_dict = generate_data_dict(args.omni3d_dataset_path, args.dataset, args.oracle_2d, args.mode)

    for dataset in data_dict.keys():
        answer_all = []
        # data_dict[dataset] = data_dict[dataset][:10]
        instances = data_dict[dataset][global_rank::world_size]
        for instance in tqdm(instances, total=len(instances), disable=global_rank != 0):
            image = PIL.Image.open(instance["image_path"])
            print(f"Image size: {image.size}")
            image_path = instance["image_path"]

            # use geocalib to get intrinsic
            image_geo = geocalib_model.load_image(instance["image_path"]).cuda()
            geo_results = geocalib_model.calibrate(image_geo, camera_model="pinhole")
            K = geo_results["camera"].K[0].cpu().numpy()
            instance["K"] = K.tolist()

            # try to load the response from the cache
            cache_path = os.path.join(args.output_dir, "cache", f"{dataset}-{instance['cache_id']}.txt")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if os.path.exists(cache_path):
                response = io.load(cache_path)
                termcolor.cprint(f"Loading response from {cache_path}: {response}", "green")
            else:
                question = "Detect the 3D bounding box of <mask>."
                instance["bbox2D"] = contract_box(instance["bbox2D"], scale=0.1, image_size=(image.height, image.width))
                normalized_bbox = normalize_bbox(instance["bbox2D"], image.height, image.width)
                mask = Mask("bbox", [normalized_bbox])
                image_content = Image(path=image_path, K=instance["K"])
                # image_content = Image(path=image_path)
                time_start = time.time()
                response = model.generate_content([image_content, question, mask], generation_config=generation_config)
                time_end = time.time()
                print(f"Time taken: {time_end - time_start} seconds")
                print(response)
                termcolor.cprint(f"Saving response to {cache_path}: {response}", "blue")
                io.save(cache_path, response)

            try:
                pattern = r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
                match = re.search(pattern, response.strip())
                if not match:
                    raise ValueError("Pattern not matched.")

                center_str, dim_str, rot_str, alt, label = match.groups()
                box_center = [float(x) for x in center_str.split(",")]
                box_dimension = [float(x) for x in dim_str.split(",")][2::-1]
                box_3d = box_center + box_dimension
                box_rot_euler = [float(x) for x in rot_str.split(",")]
                box_rot_mat = SR.from_euler("xyz", box_rot_euler, degrees=True).as_matrix()

                box_corners, box_faces = get_cuboid_verts_faces(box_3d, box_rot_mat)
                box_corners = box_corners.cpu().numpy().tolist()
                center_2D_x, center_2D_y = project_3d_to_2d(
                    box_center[0], box_center[1], box_center[2], np.array(instance["K"])
                )

                # if "bbox3D_cam" in instance:
                #     ap_thres_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
                #     iou, ap = computeiou(box_corners, instance['bbox3D_cam'], ap_thres_list)
                #     print(f"IoU: {iou.item()}, AP: {ap}")
                #     # score = iou.item() + (random.random()*0.01)
                #     score = random.random()
                # else:

                # if instance["score"] < 0.2:
                #     continue

                # use the distance betweem box_center and instance["bbox2D"]'s center as score, and if out of bound set score to 0
                """
                bbox2D_center = [(instance["bbox2D"][0] + instance["bbox2D"][2]) / 2, (instance["bbox2D"][1] + instance["bbox2D"][3]) / 2]
                w = image.width
                h = image.height
                distance = np.linalg.norm(np.array([center_2D_x, center_2D_y]) - np.array(bbox2D_center))
                # check if box_center is within half-h and half-w from image center
                if not (0 <= center_2D_x <= w and 0 <= center_2D_y <= h):
                    score = 0.001
                else:
                    # linear falloff with distance
                    score = max(0, 1 - distance / 100)
                
                # print(f"Dist: {distance}, Score: {score}")
                # if score < 0.5:
                #     continue
                """

                score = instance["score"]

                # torch.distributed.breakpoint()

                answer = {}
                answer["instance_info"] = {
                    "image_id": instance["image_id"],
                    "category_id": instance["category_id"],
                    "bbox": instance["bbox"],  # x, y, w, h
                    "bbox2D": instance["bbox2D"],  # x1, y1, x2, y2
                    "score": score,
                    # "category_name": instance["category_name"],
                    "bbox3D": box_corners,
                    "depth": box_center[-1],
                    "center_cam": box_center,
                    "dimensions": box_dimension,
                    "pose": box_rot_mat.tolist(),
                    "center_2d": [center_2D_x, center_2D_y],
                    "R": box_rot_mat.tolist(),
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
                # if vis_idx <= 50:
                #     visualize_answer(merged, args.output_dir)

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
