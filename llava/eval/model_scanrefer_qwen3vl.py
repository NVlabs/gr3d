import argparse
import itertools
import json
import os
import re
from collections import defaultdict
from typing import Any, List, Tuple


from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

import numpy as np
import PIL
import torch
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
import sys
import random
import termcolor
import math

# import llava
# from llava import conversation as clib
# from llava.eval.ovmono3d_utils.eval_utils import (
#     generate_data_dict,
#     get_cuboid_verts_faces,
#     project_3d_to_2d,
#     visualize_answer,
#     computeiou,
# )
# from llava.media import Image, Mask, Points
# from llava.mm_utils import (
#     dynamic_process_images_and_prompt,
#     dynamic_process_masks,
#     process_images,
#     process_masks,
# )
from llava.eval.ovmono3d_utils.threedod import EulerDepthInstance3DBoxes
from llava.utils import distributed as dist
# from llava.utils.media import extract_media
# from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


# sys.path.append("/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/ovmono3d")
# from cubercnn import util, vis
# from scipy.spatial.transform import Rotation as R

import re
from typing import List, Tuple
from PIL import ImageDraw, ImageFont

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


def build_messages(images, query):
    content = []
    times = [i for i in range(len(images))]

    for t, image in zip(times, images):
        content.append({
            "type": "text",
            "text": f"<{t:.1f} seconds>"
        })
        content.append({
            "type": "image",
            "image": image
        })

    content.append({
        "type": "text",
        "text": (
            f'Given the query "{query}", for each frame, detect and localize '
            'the visual content described by the given textual query in JSON format. '
            'If the visual content does not exist in a frame, skip that frame. '
            'Output Format: '
            '[{"time": 1.0, "bbox_2d": [x_min, y_min, x_max, y_max], "label": ""}, ...].'
        )
    })

    return [{
        "role": "user",
        "content": content
    }]

def visualize_grounded_roi(oracle_frame_path: str, oracle_bbox: Tuple[float, float, float, float],
                           pred_frame_path: str, pred_bbox: Tuple[float, float, float, float],
                           query: str, output_path: str):
    """
    Plot 2D bounding boxes side by side (oracle left, prediction right) and add query text below.
    
    Args:
        oracle_frame_path: Path to the oracle (ground truth) frame image
        oracle_bbox: Normalized bounding box coordinates (x1, y1, x2, y2) in [0, 1] for oracle
        pred_frame_path: Path to the prediction frame image
        pred_bbox: Normalized bounding box coordinates (x1, y1, x2, y2) in [0, 1] for prediction
        query: Query text to display below the images
        output_path: Path to save the visualization
    """
    # Load both images
    oracle_img = PIL.Image.open(oracle_frame_path)
    pred_img = PIL.Image.open(pred_frame_path)
    
    # Resize images to the same height (use the smaller height to maintain aspect ratio)
    target_height = min(oracle_img.height, pred_img.height)
    oracle_aspect = oracle_img.width / oracle_img.height
    pred_aspect = pred_img.width / pred_img.height
    
    oracle_width = int(target_height * oracle_aspect)
    pred_width = int(target_height * pred_aspect)
    
    oracle_img = oracle_img.resize((oracle_width, target_height), PIL.Image.Resampling.LANCZOS)
    pred_img = pred_img.resize((pred_width, target_height), PIL.Image.Resampling.LANCZOS)
    
    # Convert normalized coordinates to pixel coordinates for oracle
    oracle_x1 = int(oracle_bbox[0] * oracle_width)
    oracle_y1 = int(oracle_bbox[1] * target_height)
    oracle_x2 = int(oracle_bbox[2] * oracle_width)
    oracle_y2 = int(oracle_bbox[3] * target_height)
    
    # Convert normalized coordinates to pixel coordinates for prediction
    pred_x1 = int(pred_bbox[0] * pred_width)
    pred_y1 = int(pred_bbox[1] * target_height)
    pred_x2 = int(pred_bbox[2] * pred_width)
    pred_y2 = int(pred_bbox[3] * target_height)
    
    # Draw bounding boxes
    oracle_draw = ImageDraw.Draw(oracle_img)
    oracle_draw.rectangle([oracle_x1, oracle_y1, oracle_x2, oracle_y2], outline="green", width=3)
    
    pred_draw = ImageDraw.Draw(pred_img)
    pred_draw.rectangle([pred_x1, pred_y1, pred_x2, pred_y2], outline="red", width=3)
    
    # Create side-by-side layout
    spacing = 10  # spacing between images
    label_height = 30  # space for labels above images
    
    # Prepare font for text wrapping calculation
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
            font_bold = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        except:
            font = ImageFont.load_default()
            font_bold = ImageFont.load_default()
    
    # Wrap query text first to calculate needed height
    total_width = oracle_width + spacing + pred_width
    max_width = total_width - 20
    words = query.split()
    lines = []
    current_line = []
    current_width = 0
    
    # Create a temporary draw object for text width calculation
    temp_img = PIL.Image.new('RGB', (total_width, 100), color='white')
    temp_draw = ImageDraw.Draw(temp_img)
    
    for word in words:
        word_width = temp_draw.textlength(word + " ", font=font)
        if current_width + word_width <= max_width:
            current_line.append(word)
            current_width += word_width
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]
            current_width = word_width
    
    if current_line:
        lines.append(" ".join(current_line))
    
    # Calculate text height dynamically
    text_height = max(80, len(lines) * 20 + 20)  # at least 80, but more if needed
    total_height = label_height + target_height + text_height
    
    combined_img = PIL.Image.new('RGB', (total_width, total_height), color='white')
    
    # Paste images side by side
    combined_img.paste(oracle_img, (0, label_height))
    combined_img.paste(pred_img, (oracle_width + spacing, label_height))
    
    # Draw labels and text
    draw_text = ImageDraw.Draw(combined_img)
    
    # Draw labels above images
    draw_text.text((oracle_width // 2 - 30, 5), "Oracle", fill="green", font=font_bold)
    draw_text.text((oracle_width + spacing + pred_width // 2 - 40, 5), "Prediction", fill="red", font=font_bold)
    
    # Draw query text below images
    y_offset = label_height + target_height + 10
    for line in lines:
        draw_text.text((10, y_offset), line, fill="black", font=font)
        y_offset += 20
    
    # Save the combined image
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    combined_img.save(output_path)
    print(f"Saved visualization to {output_path}")


def parse_json_bboxes_1000(obj: Any) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    """
    Parse the *first* successfully-decodable JSON object/array found in `obj`
    (even if the input string is truncated), and return:
      [(frame_idx, (x1, y1, x2, y2)), ...]

    Notes:
    - Robust to obj being str/list/dict/already-parsed.
    - Robust to code fences (complete or incomplete).
    - If the JSON is truncated, it returns as many *complete* items as possible.
    - Coordinates are returned as-is (no scaling/normalization).
    """

    def _strip_json_fence_lenient(s: str) -> str:
        s = s.strip()
        # complete fence
        m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # opening fence only (truncated)
        m2 = re.match(r"^```(?:json)?\s*([\s\S]*)$", s, flags=re.IGNORECASE)
        if m2:
            return m2.group(1).strip()
        return s

    def _first_json_value_from_text(s: str) -> Any:
        """
        Scan `s` left-to-right and return the first JSON value that can be decoded.
        - Prefers arrays/objects, but will accept any JSON value.
        - Uses json.JSONDecoder.raw_decode so it can start mid-string.
        """
        dec = json.JSONDecoder()

        # optional fast path: if whole string is valid JSON
        try:
            return json.loads(s)
        except Exception:
            pass

        # scan for plausible starts of JSON
        for i, ch in enumerate(s):
            if ch not in "{[\"-0123456789tfn":
                continue
            try:
                val, _ = dec.raw_decode(s, i)
                return val
            except Exception:
                continue

        raise ValueError("No decodable JSON value found")

    def _parse_partial_json_array(s: str) -> List[Any]:
        """
        If `s` starts with '[', parse as many complete values as possible.
        Otherwise, decode a single JSON value.
        """
        s = s.lstrip()
        if not s:
            return []

        if not s.startswith("["):
            # single value
            val = _first_json_value_from_text(s)
            return val if isinstance(val, list) else [val]

        dec = json.JSONDecoder()
        i = 1  # after '['
        n = len(s)
        out: List[Any] = []

        while i < n:
            while i < n and s[i] in " \t\r\n,":
                i += 1
            if i >= n or s[i] == "]":
                break
            try:
                val, j = dec.raw_decode(s, i)
            except Exception:
                break  # truncated tail
            out.append(val)
            i = j

        return out

    def _to_python_first_success(x: Any) -> Any:
        # If list: try each element in order; return first that yields any data.
        if isinstance(x, list):
            # common case: single string
            if len(x) == 1:
                return _to_python_first_success(x[0])
            for elem in x:
                try:
                    parsed = _to_python_first_success(elem)
                    # accept first "useful" parse
                    if parsed is not None:
                        if isinstance(parsed, list) and len(parsed) == 0:
                            continue
                        return parsed
                except Exception:
                    continue
            raise ValueError("No decodable JSON found in list elements")

        # If dict: already parsed
        if isinstance(x, dict):
            return x

        # If string: strip fences, then find first JSON value and parse it (partially if array truncated)
        if isinstance(x, str):
            s = _strip_json_fence_lenient(x)
            val = _first_json_value_from_text(s)

            # If we found an array and the original string may be truncated, parse partial from the array start
            if isinstance(val, list):
                # find where that array likely starts: first '[' after the decode start
                idx = s.find("[")
                if idx != -1:
                    return _parse_partial_json_array(s[idx:])
                return val

            # If we found a dict, just return it
            return val

        # otherwise: already-parsed list?
        if isinstance(x, tuple):
            return list(x)

        return x

    data = _to_python_first_success(obj)

    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list/dict, got {type(data)}")

    results: List[Tuple[int, Tuple[float, float, float, float]]] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        bbox = item.get("bbox_2d", None)
        if bbox is None or not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            continue

        t = item.get("time", 0)
        try:
            frame_idx = int(float(t))
        except Exception:
            frame_idx = 0

        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except Exception:
            continue

        results.append((frame_idx, (x1, y1, x2, y2)))

    return results

def vis_detection(pil_image, dets, K):
    # Convert PIL image to numpy array
    im = np.array(pil_image)

    K = np.array(K)
    meshes = []
    meshes_text = []

    if len(dets) > 0:
        for idx, det in enumerate(dets):

            bbox3D = det["box_3d"][:6]

            color = [c / 255.0 for c in util.get_color(idx)]

            euler_angles = det["box_3d"][-3:]
            r_back = R.from_euler("xyz", euler_angles, degrees=True)
            rot_matrix_back = r_back.as_matrix()

            box_mesh = util.mesh_cuboid(bbox3D, rot_matrix_back.tolist(), color=color)
            meshes.append(box_mesh)
            meshes_text.append(f'{det["label"]}')

    if len(meshes) > 0:
        im_drawn_rgb, im_topdown, _ = vis.draw_scene_view(
            im, K, meshes, text=meshes_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
        )
        return PIL.Image.fromarray(im_drawn_rgb.astype(np.uint8)), PIL.Image.fromarray(im_topdown.astype(np.uint8))
    else:
        raise ValueError("No detections found")

def get_3d_box_corners(center, box_size):
    ''' box_size is array(l,w,h), heading_angle is radius clockwise from pos x axis, center is xyz of box center
        output (8,3) array for 3D box cornders
        Similar to utils/compute_orientation_3d
    '''
    l,w,h = box_size
    # x_corners = [l/2,l/2,-l/2,-l/2,l/2,l/2,-l/2,-l/2]
    # y_corners = [h/2,h/2,h/2,h/2,-h/2,-h/2,-h/2,-h/2]
    # z_corners = [w/2,-w/2,-w/2,w/2,w/2,-w/2,-w/2,w/2]
    x_corners = [l/2,l/2,-l/2,-l/2,l/2,l/2,-l/2,-l/2]
    y_corners = [w/2,-w/2,-w/2,w/2,w/2,-w/2,-w/2,w/2]
    z_corners = [h/2,h/2,h/2,h/2,-h/2,-h/2,-h/2,-h/2]
    corners_3d = np.vstack([x_corners,y_corners,z_corners])
    corners_3d[0,:] = corners_3d[0,:] + center[0]
    corners_3d[1,:] = corners_3d[1,:] + center[1]
    corners_3d[2,:] = corners_3d[2,:] + center[2]
    corners_3d = np.transpose(corners_3d)
    return corners_3d

def get_box3d_min_max(corner):
    ''' Compute min and max coordinates for 3D bounding box
        Note: only for axis-aligned bounding boxes

    Input:
        corners: numpy array (8,3), assume up direction is Z (batch of N samples)
    Output:
        box_min_max: an array for min and max coordinates of 3D bounding box IoU

    '''

    min_coord = corner.min(axis=0)
    max_coord = corner.max(axis=0)
    x_min, x_max = min_coord[0], max_coord[0]
    y_min, y_max = min_coord[1], max_coord[1]
    z_min, z_max = min_coord[2], max_coord[2]
    
    return x_min, x_max, y_min, y_max, z_min, z_max

def box3d_iou(corners1, corners2):
    ''' Compute 3D bounding box IoU.

    Input:
        corners1: numpy array (8,3), assume up direction is Z
        corners2: numpy array (8,3), assume up direction is Z
    Output:
        iou: 3D bounding box IoU

    '''

    x_min_1, x_max_1, y_min_1, y_max_1, z_min_1, z_max_1 = get_box3d_min_max(corners1)
    x_min_2, x_max_2, y_min_2, y_max_2, z_min_2, z_max_2 = get_box3d_min_max(corners2)
    xA = np.maximum(x_min_1, x_min_2)
    yA = np.maximum(y_min_1, y_min_2)
    zA = np.maximum(z_min_1, z_min_2)
    xB = np.minimum(x_max_1, x_max_2)
    yB = np.minimum(y_max_1, y_max_2)
    zB = np.minimum(z_max_1, z_max_2)
    inter_vol = np.maximum((xB - xA), 0) * np.maximum((yB - yA), 0) * np.maximum((zB - zA), 0)
    box_vol_1 = (x_max_1 - x_min_1) * (y_max_1 - y_min_1) * (z_max_1 - z_min_1)
    box_vol_2 = (x_max_2 - x_min_2) * (y_max_2 - y_min_2) * (z_max_2 - z_min_2)
    iou = inter_vol / (box_vol_1 + box_vol_2 - inter_vol + 1e-8)

    return iou 


def camera_to_world(points_camera: np.ndarray, extrinsic_c2w: np.ndarray):
    """
    Transform camera-space points into world coordinates.

    Args:
        points_camera (np.ndarray): (V, H*W, 4) homogeneous camera coordinates
        extrinsic_c2w (np.ndarray): (V, 4, 4) camera-to-world matrices
        H, W (int): image height and width

    Returns:
        np.ndarray: (V, H*W, 3) world coordinates
    """
    V, N, _ = points_camera.shape  # N = H*W
    # Make homogeneous coords (x, y, z, 1)
    ones = np.ones((V, N, 1), dtype=points_camera.dtype)
    cam_coords_h = np.concatenate([points_camera, ones], axis=-1)  # (V, H*W, 4)

    # Apply batched matrix multiplication
    world_coords = np.einsum('vij,vpj->vpi', extrinsic_c2w, cam_coords_h)  # (V, H*W, 4)

    # Normalize by homogeneous coordinate
    world_coords = world_coords[..., :3] / world_coords[..., 3:4]  # (V, H*W, 3)

    return world_coords 


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # # Load SVILA model & conversation mode
    # model = llava.load(args.model_path_single, model_base=args.model_base, devices=devices)
    # clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    # model.to(dtype=torch.bfloat16)
    # model.config.model_dtype = torch.bfloat16

    # model_multi = llava.load(args.model_path_multi, model_base=args.model_base, devices=devices)
    # clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    # model_multi.to(dtype=torch.bfloat16)
    # model_multi.config.model_dtype = torch.bfloat16

    # Set up generation config
    # generation_config = model.default_generation_config
    # if args.generation_config is not None:
    #     generation_config.update(**args.generation_config)

    # default: Load the model on the available device(s)
    device_map = {"": f"cuda:{devices[0]}"}
    model = AutoModelForImageTextToText.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct", dtype="auto", device_map=device_map, attn_implementation="flash_attention_2",
    )

    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    generation_config = GenerationConfig().from_pretrained("Qwen/Qwen3-VL-8B-Instruct", do_sample=False)


    video_processor = VideoProcessor(
        video_folder="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data",
        frame_sampling_strategy="uniform",
        enable_points_align=True,
        enable_incorrect_rotation=False,
    )

    # Prepare data dict
    # data_dict = generate_data_dict(args.omni3d_dataset_path, args.oracle_2d, args.mode)
    instances = json.load(open(os.path.expanduser(args.input_path)))
    random.shuffle(instances)

    # Prepare proposal
    with open(os.path.join("/lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/Video-3D-LLM_data/metadata", "scannet_val_pred_box.json")) as f:
        scan2obj = json.load(f)

    answer_all = []

    instances = instances[global_rank::world_size]
    for instance in tqdm(instances, total=len(instances), disable=global_rank != 0):
        # handle missing selected_frame
        # if "selected_frame" not in instance:
        #     answer = instance.copy()
        #     answer["iou"] = 0
        #     answer["refined_iou"] = 0
        #     answer["overall_iou25"] = 0
        #     answer["overall_iou50"] = 0
        #     answer["overall_refined_iou25"] = 0
        #     answer["overall_refined_iou50"] = 0
        #     answer_all.append(answer)
        #     continue

        cache_path = os.path.join(args.output_dir, "cache", f"{instance['id']}.json")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                        answer = json.load(f)
                termcolor.cprint(f"Loading answer from {cache_path}: {answer}", "green")
                answer_all.append(answer)
                continue
            except:
                pass


        # Run multi-view model first to gorund 2D box
        video_dict = video_processor.process_3d_video(
            instance["video"],
            force_sample=True,
            frames_upbound=32,
            # frame_indices=instance["frame_indices"],
        )

        contents = []
        if "query" not in instance:
            instance["query"] = instance["conversations"][0]["value"].replace("<image>Identify the object according to the following description.\n", "")

        messages = build_messages(video_dict["frame_files"], instance["query"])

        # Preparation for inference
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(model.device)

        # Inference: Generation of the output
        generated_ids = model.generate(**inputs, max_new_tokens=128, generation_config=generation_config)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        print(response)
        print("-" * 100)
        
        try:
            grounded_rois = parse_json_bboxes_1000(response)
        except Exception as e:
            print(f"Error parsing response , {e}")
            print(response)
            answer = instance.copy()
            answer["iou"] = 0
            answer["refined_iou"] = 0
            answer["overall_iou25"] = 0
            answer["overall_iou50"] = 0
            answer["overall_refined_iou25"] = 0
            answer["overall_refined_iou50"] = 0
            answer_all.append(answer)
            with open(cache_path, "w") as f:
                json.dump(answer, f, indent=2)
            continue

        if len(grounded_rois) == 0 or grounded_rois[0][0] > 32:
            answer = instance.copy()
            answer["iou"] = 0
            answer["refined_iou"] = 0
            answer["overall_iou25"] = 0
            answer["overall_iou50"] = 0
            answer["overall_refined_iou25"] = 0
            answer["overall_refined_iou50"] = 0
            answer_all.append(answer)
            continue
        else:
            selected_frame = grounded_rois[0][0]
            grounded_roi = grounded_rois[0][1]

        # Visualize grounded ROI on the selected frame
        frame_path = video_dict["frame_files"][selected_frame]
        output_dir = os.path.expanduser(args.output_dir) if hasattr(args, 'output_dir') else "./visualizations"
        os.makedirs(output_dir, exist_ok=True)
        # Create a unique filename based on instance info
        instance_id = instance.get("instance_id", f"instance_{len(answer_all)}")
        video_name = instance.get("video", "unknown").replace("/", "_")
        output_path = os.path.join(output_dir, f"{video_name}_{instance_id}_grounded_roi.png")

        # oracle_frame_path = instance["selected_frame"]["frame_path"]
        # oracle_image = PIL.Image.open(oracle_frame_path)
        # oracle_bbox = [instance["selected_frame"]["box"][0]/oracle_image.width, instance["selected_frame"]["box"][1]/oracle_image.height, instance["selected_frame"]["box"][2]/oracle_image.width, instance["selected_frame"]["box"][3]/oracle_image.height]

        # visualize_grounded_roi(oracle_frame_path, tuple(oracle_bbox), frame_path, tuple(grounded_roi), instance["query"], output_path)

        question = f"""Given the query: '{instance["query"]}'. Locate the object in the provided image and output their positions and dimensions using 3D bounding boxes. The results must be in the JSON format: `[{{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],"label":"category"}}]`."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": video_dict["frame_files"][selected_frame],
                        "min_pixels": 50176,
                        "max_pixels": 50176,
                    },
                    {"type": "text", "text": question},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=128, generation_config=generation_config)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        print(response)
        print("-" * 100)
        
        try:
            bbox_3d_results = parse_bbox_3d_from_text(response)

            pred_box = bbox_3d_results[0]
            intrinsic = instance["selected_frame"]["intrinsic"]
            cam_params = {"fx": intrinsic[0][0], "fy": intrinsic[1][1], "cx": intrinsic[0][2], "cy": intrinsic[1][2]}
            box_corners, bbox2d_xyxy, bbox2d_xywh = convert_3dbbox(pred_box["bbox_3d"], cam_params)
            box_corners = np.array(box_corners)

            # center_str, dim_str, rot_str, alt, label = match.groups()
            # box_center = [float(x) for x in center_str.split(",")]
            # box_dimension = [float(x) for x in dim_str.split(",")][2::-1]
            # box_3d = box_center + box_dimension
            # box_rot_euler = [float(x) for x in rot_str.split(",")]
            # box_rot_mat = SR.from_euler("xyz", box_rot_euler, degrees=True).as_matrix()
            # dets = [{"label": instance["query"], "box_3d": box_3d+box_rot_euler}]

            # box_corners, box_faces = get_cuboid_verts_faces(box_3d, box_rot_mat)
            # box_corners = box_corners.cpu().numpy() # .tolist()
            # # center_2D_x, center_2D_y = project_3d_to_2d(
            # #     box_center[0], box_center[1], box_center[2], np.array(instance["intrinsic"])
            # # )

            pred_box_corners = camera_to_world(box_corners[None], np.array(video_dict["poses"][selected_frame])[None])[0]
            gt_box_corners = get_3d_box_corners(instance["box"][:3], instance["box"][3:6])
            iou = box3d_iou(gt_box_corners, pred_box_corners)

            # do propodal refinement
            use_distance = True
            proposals = scan2obj[instance["video"]]

            iou_refined = False
            max_iou = 0
            refined_corners = pred_box_corners
            for proposal in proposals:
                cur_bbox = proposal + [0, 0, 0]
                try:
                    cur_bbox = EulerDepthInstance3DBoxes(torch.tensor([cur_bbox]))
                    proposal_corners = cur_bbox.corners[0].cpu().numpy()
                    cur_iou = box3d_iou(pred_box_corners, proposal_corners)

                except Exception as e:
                    print(f"Error in calculating IoU: {e}")
                    continue
                if cur_iou > max_iou:
                    max_iou = cur_iou
                    refined_corners = proposal_corners
                    iou_refined = True

            if not iou_refined:
                pred_center = pred_box_corners.mean(axis=0)

                min_dist = float('inf')
                refined_corners = None

                for proposal in proposals:
                    cur_bbox = proposal + [0, 0, 0]
                    try:
                        cur_bbox = EulerDepthInstance3DBoxes(torch.tensor([cur_bbox], dtype=torch.float32))
                        proposal_corners = cur_bbox.corners[0].cpu().numpy()  # (8, 3)
                        proposal_center = proposal_corners.mean(axis=0)       # (3,)
                        cur_dist = np.linalg.norm(proposal_center - pred_center)

                    except Exception as e:
                        print(f"Error in calculating center distance: {e}")
                        continue
                    if cur_dist < min_dist:
                        min_dist = cur_dist
                        refined_corners = proposal_corners

            refined_iou = box3d_iou(gt_box_corners, refined_corners)
            print(termcolor.colored(f"Before Refined IoU: {iou}, After Refined IoU: {refined_iou}", "yellow"))

            # if iou < 0.1:
            """
            pred_image, pred_topdown = vis_detection(image, dets, instance["selected_frame"]["intrinsic"])
            
            # gt_image, gt_topdown = vis_detection(image, gt_dets, instance["intrinsic"])
            pred_image.save(f"./pred_image.png")
            pred_topdown.save(f"./pred_topdown.png")
            breakpoint()
            """

            answer = instance.copy()
            answer["pred_box_corners"] = pred_box_corners.tolist()
            answer["gt_box_corners"] = gt_box_corners.tolist()
            answer["refined_box_corners"] = refined_corners.tolist()
            answer["iou"] = iou
            answer["refined_iou"] = refined_iou
            answer["overall_iou25"] = int(iou >= 0.25)
            answer["overall_iou50"] = int(iou >= 0.50)
            answer["overall_refined_iou25"] = int(refined_iou >= 0.25)
            answer["overall_refined_iou50"] = int(refined_iou >= 0.50)
            answer_all.append(answer)

            with open(cache_path, "w") as f:
                json.dump(answer, f, indent=2)

        except Exception as e:
            print(f"Error parsing response , {e}")
            print(response)
            answer = instance.copy()
            answer["iou"] = 0
            answer["refined_iou"] = 0
            answer["overall_iou25"] = 0
            answer["overall_iou50"] = 0
            answer["overall_refined_iou25"] = 0
            answer["overall_refined_iou50"] = 0
            answer_all.append(answer)
            with open(cache_path, "w") as f:
                json.dump(answer, f, indent=2)
            pass

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            iou_all = []
            iou_25_all = []
            iou_50_all = []
            refined_iou_all = []
            refined_iou_25_all = []
            refined_iou_50_all = []
            for instance in answer_all:
                iou_all.append(instance["iou"])
                iou_25_all.append(instance["overall_iou25"])
                iou_50_all.append(instance["overall_iou50"])
                refined_iou_all.append(instance["refined_iou"])
                refined_iou_25_all.append(instance["overall_refined_iou25"])
                refined_iou_50_all.append(instance["overall_refined_iou50"])

            print(f"Mean IoU: {sum(iou_all) / len(iou_all)}")
            print(f"Mean IoU 25: {sum(iou_25_all) / len(iou_25_all)}")
            print(f"Mean IoU 50: {sum(iou_50_all) / len(iou_50_all)}")
            print(f"Mean Refined IoU: {sum(refined_iou_all) / len(refined_iou_all)}")
            print(f"Mean Refined IoU 25: {sum(refined_iou_25_all) / len(refined_iou_25_all)}")
            print(f"Mean Refined IoU 50: {sum(refined_iou_50_all) / len(refined_iou_50_all)}")

        # # save instance to json
        # output_dir = os.path.expanduser(args.output_dir)
        # os.makedirs(output_dir, exist_ok=True)
        # with open(f"{output_dir}/erqa_output.json", "w") as f:
        #     json.dump(answer_all, f, indent=2)
        # print(f"Saved erqa_output.json to {output_dir}")

        # # save accuracy to json
        # with open(f"{output_dir}/erqa_accuracy.json", "w") as f:
        #     json.dump(accuracy_by_question_type, f, indent=2)
        # print(f"Saved erqa_accuracy.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path-single",
        type=str,
        default="/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA/runs/shared_train/cvpr-det-v1",
    )
    parser.add_argument(
        "--model-path-multi",
        type=str,
        default="/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA/runs/train/rvila-svila-mv-only-v2",
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--input-path",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/Video-3D-LLM_data/processed/scanrefer_vg_val_rvila_style.json",
    )
    # /lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/Video-3D-LLM_data/processed/scanrefer_val_rvila_style.json
    # /lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/data/RVILA-data/3D-detection/VG-LLM-Data/evaluation/scanrefer/scanrefer_val_32frames_rvila_style.json
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA/runs/eval/rebuttal_scanrefer_qwen3vl",
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dataset", type=str, default="coco")
    parser.add_argument("--prompt_type", type=str, default="bbox")
    parser.add_argument("--oracle-2d", type=str, default="gt", choices=["gt", "gdino"])
    parser.add_argument("--mode", type=str, default="base", choices=["base", "novel"])
    args = parser.parse_args()

    eval_model(args)
