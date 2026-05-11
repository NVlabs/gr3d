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

"""GR3D 3D-detection inference demo.

Two modes:

  detect  — open-set 3D detection by category:
            python demo/detect3d.py --model-path <ckpt> detect --query chair

  region  — region-prompted 3D box prediction. Pass a 2D bbox in
            normalized [0, 1000] coordinates (Qwen-VL style); the model
            outputs the 3D box of whatever lies inside that bbox
            (category is inferred from the region):
            python demo/detect3d.py --model-path <ckpt> region --bbox 336,255,507,509

Both modes default to demo/demo_image.jpg with the intrinsics provided in
DEFAULT_K. The visualization (3-panel: 2D boxes / 3D rendered / top-down)
is written to demo/out/visualize/<mode>/<image_id>.jpg.
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import PIL.Image
import torch
from scipy.spatial.transform import Rotation as SR

import llava
from llava import conversation as clib
from llava.eval.model_cotdet3d import parse_2d3d_boxes
from llava.eval.ovmono3d_utils.eval_utils import (
    get_cuboid_verts_faces,
    project_3d_to_2d,
    visualize_answer,
)
from llava.media import Image, Mask

_PATTERN_3D = (
    r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
)


def parse_3d_only(text, K):
    """Parse `<3d_box ...>` tags when the model only emits 3D (region mode).

    Mirrors parse_2d3d_boxes' 3D path: reverses dims (l,h,w) → (w,h,l) to
    match cubercnn convention, builds the 8-corner cuboid, projects the
    center back to image space.
    """
    out = []
    for center_str, dim_str, rot_str, alt, label in re.findall(_PATTERN_3D, text):
        center = [float(x.strip()) for x in center_str.split(",")]
        dims_raw = [float(x.strip()) for x in dim_str.split(",")]
        rot_euler_deg = [float(x.strip()) for x in rot_str.split(",")]
        if len(center) != 3 or len(dims_raw) != 3 or len(rot_euler_deg) != 3:
            continue
        dims_xyz = dims_raw[2::-1]
        box_3d = center + dims_xyz
        rot_mat = SR.from_euler("xyz", rot_euler_deg, degrees=True).as_matrix()
        corners, _ = get_cuboid_verts_faces(box_3d, rot_mat)
        cx_2d, cy_2d = project_3d_to_2d(center[0], center[1], center[2], np.array(K))
        out.append({
            "label": label,
            "alt": alt,
            "box3d_center_xyz": center,
            "box3d_dimensions_xyz": dims_xyz,
            "box3d_rotation_mat": rot_mat,
            "box3d_corners": corners.cpu().numpy().tolist(),
            "box3d_center_2d": [cx_2d, cy_2d],
        })
    return out

DEFAULT_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "demo_image.jpg")
DEFAULT_K = [[529.5, 0.0, 365.0], [0.0, 529.5, 265.0], [0.0, 0.0, 1.0]]
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "out")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True)
    p.add_argument("--image", default=DEFAULT_IMAGE_PATH)
    p.add_argument("--K", default=json.dumps(DEFAULT_K),
                   help="Camera intrinsics as a 3x3 JSON list. Defaults to the SUN RGB-D-style intrinsics provided for the bundled demo image.")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--conv-mode", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=128)

    sub = p.add_subparsers(dest="mode", required=True)
    p_det = sub.add_parser("detect", help="open-set 3D detection by category")
    p_det.add_argument("--query", required=True, help="category name, e.g. 'chair'")

    p_reg = sub.add_parser("region", help="3D box prediction for a given 2D bbox")
    p_reg.add_argument("--bbox", required=True,
                       help="normalized [0, 1000] coordinates 'x1,y1,x2,y2'")

    return p.parse_args()


def build_prompt(args, image_size, K):
    image_content = Image(path=args.image, K=K)
    if args.mode == "detect":
        question = f"Detect the 3D bounding box of {args.query}."
        return [image_content, question], dict(streaming_cot=True)

    # region mode: bbox is in normalized [0, 1000] (Qwen-VL convention).
    # Convert to [0, 1] for the Mask, use the literal <mask> token in
    # the question so the model conditions its 3D-box prediction on the
    # supplied region (single-shot, no streaming CoT).
    x1, y1, x2, y2 = (float(v) for v in args.bbox.split(","))
    mask = Mask("bbox", [[x1 / 1000, y1 / 1000, x2 / 1000, y2 / 1000]])
    question = "Detect the 3D bounding box of <mask>."
    return [image_content, question, mask], dict(streaming_cot=False)


def _instance_from_pred(pred, image_id):
    return {
        "image_id": image_id,
        "category_id": 0,
        "category_name": pred["label"],
        "bbox": pred["box2d_abs_xywh"],
        "bbox2D": pred["box2d_abs_xyxy"],
        "score": 1.0,
        "bbox3D": pred["box3d_corners"],
        "depth": pred["box3d_center_xyz"][-1],
        "center_cam": pred["box3d_center_xyz"],
        "dimensions": pred["box3d_dimensions_xyz"],
        "pose": pred["box3d_rotation_mat"].tolist(),
        "center_2d": pred["box3d_center_2d"],
        "R": pred["box3d_rotation_mat"].tolist(),
    }


def build_answer(args, parsed, image_size, K, input_bbox=None):
    """Reshape parsed predictions into the dict shape visualize_answer expects.

    For region mode, the 2D bbox is the user-supplied input (not a model
    prediction), so we splice it onto each parsed 3D box and tag the
    instance with user_input=True (visualize_answer renders such boxes
    in red without a label).
    """
    W, H = image_size
    image_id = os.path.splitext(os.path.basename(args.image))[0]
    instances = []
    for pred in parsed:
        if input_bbox is not None:
            x1, y1, x2, y2 = input_bbox
            pred = {
                **pred,
                "box2d_abs_xyxy": [x1, y1, x2, y2],
                "box2d_abs_xywh": [int(round(x1)), int(round(y1)),
                                    int(round(x2 - x1)), int(round(y2 - y1))],
            }
        inst = _instance_from_pred(pred, image_id)
        if input_bbox is not None:
            inst["user_input"] = True
        instances.append(inst)
    return {
        "image_id": image_id,
        "image_path": args.image,
        "dataset_name": args.mode,
        "width": W,
        "height": H,
        "K": K,
        "instances": instances,
    }


def main():
    args = parse_args()
    K = json.loads(args.K)
    image = PIL.Image.open(args.image)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = llava.load(args.model_path, devices=[0])
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    gen_cfg = model.default_generation_config
    gen_cfg.update(max_new_tokens=args.max_new_tokens, temperature=0)

    prompt, mode_opts = build_prompt(args, image.size, K)

    print(f"Running {args.mode} inference ...")
    if mode_opts["streaming_cot"]:
        _, response = model.generate_content(
            prompt,
            generation_config=gen_cfg,
            streaming_cot=True,
            append_cot_prefix=False,
            cot_return_full_output=True,
        )
    else:
        response = model.generate_content(prompt, generation_config=gen_cfg)
    print("\n=== Model response ===")
    print(response)

    if args.mode == "detect":
        try:
            parsed = parse_2d3d_boxes(response.strip(), image.width, image.height, K)
        except ValueError as e:
            print(f"\n[error] Could not parse response: {e}", file=sys.stderr)
            sys.exit(1)
        answer = build_answer(args, parsed, image.size, K)
    else:
        # region mode emits only <3d_box> tags; 2D box is our --bbox input.
        parsed = parse_3d_only(response.strip(), K)
        if not parsed:
            print(f"\n[error] No <3d_box> tag found in response", file=sys.stderr)
            sys.exit(1)
        # --bbox is in [0, 1000]; expand to absolute pixels for visualization.
        x1, y1, x2, y2 = (float(v) for v in args.bbox.split(","))
        W, H = image.size
        abs_bbox = [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]
        answer = build_answer(args, parsed, image.size, K, input_bbox=abs_bbox)

    print(f"\nParsed {len(parsed)} 3D box(es). Writing visualization ...")
    visualize_answer(answer, args.out_dir)
    out_path = os.path.join(args.out_dir, "visualize", args.mode, f"{answer['image_id']}.jpg")
    print(f"  → {out_path}")


if __name__ == "__main__":
    main()
