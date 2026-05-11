# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import itertools
import json
import os
import re
from collections import defaultdict
from typing import Dict, List

import numpy as np
import PIL
import torch
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
import termcolor

import llava
from llava import conversation as clib
from llava.eval.ovmono3d_utils import _bootstrap  # noqa: F401  (sets sys.path for cubercnn)
from llava.eval.ovmono3d_utils.config import load_omni3d_config
from llava.eval.ovmono3d_utils.eval_utils import (
    generate_data_dict,
    get_cuboid_verts_faces,
    project_3d_to_2d,
    visualize_answer,
)
from llava.media import Image
from llava.utils import distributed as dist
from llava.utils import io


def parse_2d3d_boxes(text: str, image_width, image_height, K) -> List[Dict]:
    """Parse paired 2D and 3D box tags from a model response.

    Expects the model to emit, in matching order:
        <box>**Image-X**[x1,y1,x2,y2]</box>          (normalized xyxy)
        <3d_box center="x,y,z" dimensions="l,h,w" rotation="rx,ry,rz"
                alt="...">label</3d_box>            (rotation in degrees)

    Returns one dict per pair. `dimensions` is reversed to (w, h, l) to
    match the convention used by cubercnn's evaluator.

    Raises ValueError if no 2D or 3D entries are found, if any entry has
    the wrong arity, or if the 2D/3D counts differ.
    """
    W, H = image_width, image_height

    # --- 1) Parse all 2D boxes (normalized xyxy) ---
    # Captures: image tag (e.g., "Image-1") and the comma-separated coords inside [ ... ]
    pattern_2d = r"<box>\*\*([^*]+)\*\*\[(.*?)\]</box>"
    twod_matches = re.findall(pattern_2d, text)
    if not twod_matches:
        raise ValueError("No 2D <box> entries found.")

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

        # Reverse to (w, h, l) to match cubercnn's expected order.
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

        threed_list.append(
            {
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

    # --- 3) Pair counts & merge ---
    if len(twod_list) != len(threed_list):
        raise ValueError(f"Count mismatch: {len(twod_list)} x 2D boxes vs {len(threed_list)} x 3D boxes.")

    paired = []
    for two, three in zip(twod_list, threed_list):
        merged = {
            "label": three["label"],
            "alt": three["alt"],
            "image_tag": two["image_tag"],
            "box2d_norm_xyxy": two["box2d_norm_xyxy"],
            "box2d_abs_xywh": two["box2d_abs_xywh"],
            "box2d_abs_xyxy": two["box2d_abs_xyxy"],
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


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # CLI flag > OMNI3D_DATA_ROOT env var > scripts/v1_5/eval/omni3d.yaml default.
    cfg = load_omni3d_config(omni3d_root_override=args.omni3d_dataset_path)
    omni3d_root = cfg.omni3d_root

    print(f"Generating data dict for {args.oracle_2d}-{args.mode}-{args.dataset}")
    data_dict = generate_data_dict(omni3d_root, args.dataset, args.oracle_2d, args.mode, group_by_category=True)

    for dataset in data_dict.keys():
        answer_all = []
        instances = data_dict[dataset][global_rank::world_size]
        for instance in tqdm(instances, total=len(instances), disable=global_rank != 0):
            image = PIL.Image.open(instance["image_path"])
            image_path = instance["image_path"]

            # Per-instance response cache lets us resume an interrupted run.
            cache_path = os.path.join(args.output_dir, "cache", f"{dataset}-{instance['cache_id']}.txt")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if os.path.exists(cache_path):
                response = io.load(cache_path)
            else:
                question = f"Detect the 3D bounding box of {instance['category_name']}."
                image_content = Image(path=image_path, K=instance["K"])
                # streaming_cot=True with append_cot_prefix=False makes the model
                # emit 2D boxes first, then 3D boxes for each, in one stream.
                # cot_return_full_output=True returns the merged response we parse.
                _, response = model.generate_content(
                    [image_content, question],
                    generation_config=generation_config,
                    streaming_cot=True,
                    append_cot_prefix=False,
                    cot_return_full_output=True,
                )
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

            except ValueError as e:
                termcolor.cprint(
                    f"[parse-error] instance={instance['cache_id']} {e}", "red"
                )

        if dist.size() > 1:
            answer_all = dist.all_gather(answer_all)
            if not dist.is_main():
                continue
            answer_all = list(itertools.chain(*answer_all))

            # Group instances by image_id so cubercnn sees one prediction record per image.
            grouped = defaultdict(lambda: {"image_info": None, "instances": []})
            for item in answer_all:
                img_id = item["image_info"]["image_id"]
                if grouped[img_id]["image_info"] is None:
                    grouped[img_id]["image_info"] = item["image_info"]
                grouped[img_id]["instances"].append(item["instance_info"])

            new_answer_all = []
            for vis_idx, group in enumerate(grouped.values()):
                merged = group["image_info"].copy()
                merged["instances"] = group["instances"]
                new_answer_all.append(merged)
                # Dump first N images for visual inspection.
                if vis_idx < args.max_visualize:
                    visualize_answer(merged, args.output_dir)
                    vis_dir = os.path.join(args.output_dir, "visualize", merged["dataset_name"])
                    with open(os.path.join(vis_dir, f"{merged['image_id']}.txt"), "w") as f:
                        f.write(f"{merged['image_path']}\n")
                        f.write(f"{merged['K']}\n")
                    with open(os.path.join(vis_dir, f"{merged['image_id']}.json"), "w") as f:
                        json.dump(merged["instances"], f)

            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            torch.save(new_answer_all, f"{output_dir}/{dataset}.pth")
            print(f"[rank0] {len(new_answer_all)} images, {len(answer_all)} instances -> {output_dir}/{dataset}.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--omni3d-dataset-path",
        type=str,
        default=None,
        help="Override Omni3D data root. Falls back to OMNI3D_DATA_ROOT env var or scripts/v1_5/eval/omni3d.yaml.",
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset source filter, e.g. KITTI, SUNRGBD, ARKitScenes.")
    parser.add_argument("--mode", type=str, default="all", choices=["base", "novel", "all"])
    parser.add_argument("--oracle-2d", type=str, default="gt", choices=["gt", "gdino", "cube"])
    parser.add_argument("--max-visualize", type=int, default=600,
                        help="Number of leading images to dump as visualizations. 0 disables.")
    args = parser.parse_args()

    eval_model(args)
