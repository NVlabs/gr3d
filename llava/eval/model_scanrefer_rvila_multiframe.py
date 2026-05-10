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
from llava.media import Image, Mask, Points
from llava.mm_utils import (
    dynamic_process_images_and_prompt,
    dynamic_process_masks,
    process_images,
    process_masks,
)
from llava.eval.ovmono3d_utils.threedod import EulerDepthInstance3DBoxes
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


sys.path.append("/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/ovmono3d")
from cubercnn import util, vis
from scipy.spatial.transform import Rotation as R

import re
from typing import List, Tuple
from PIL import ImageDraw, ImageFont


def proposal_corners_from_list(proposals):
    pcs = []
    for proposal in proposals:
        cur_bbox = proposal + [0, 0, 0]
        try:
            cur_bbox = EulerDepthInstance3DBoxes(torch.tensor([cur_bbox], dtype=torch.float32))
            pcs.append(cur_bbox.corners[0].cpu().numpy())  # (8,3)
        except Exception as e:
            print(f"Error in converting proposal to corners: {e}")
    return pcs

def pick_proposal_by_preds(pred_boxes_corners, proposal_corners_list, mode="sum"):
    """
    mode:
      - 'sum': maximize sum_i IoU(pred_i, proposal)
      - 'max': maximize max_i IoU(pred_i, proposal)
      - 'soft': maximize sum_i max(0, IoU - t) (robust), set t below if you want
    """
    if len(proposal_corners_list) == 0:
        return None, -1.0, None

    best_j, best_score = -1, -1.0
    best_matrix = None

    for j, prop_corners in enumerate(proposal_corners_list):
        ious = np.array([box3d_iou(pred, prop_corners) for pred in pred_boxes_corners], dtype=np.float32)

        if mode == "sum":
            score = float(ious.sum())
        elif mode == "max":
            score = float(ious.max())
        else:
            t = 0.05
            score = float(np.maximum(0.0, ious - t).sum())

        if score > best_score:
            best_score = score
            best_j = j
            best_matrix = ious

    return best_j, best_score, best_matrix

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

def parse_image_bboxes(text: str) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    """
    Parse all occurrences of:
        Image-X [x1, y1, x2, y2]
    from `text` and return a list of (frame_idx, (x1, y1, x2, y2)).
    
    - X is an integer frame index.
    - x1..x2 are floats (supports signs and scientific notation).
    - Flexible spacing and separators (commas/whitespace).
    - Also matches optional bold markers like **Image-1**.
    """
    # Float pattern (supports integers, decimals, and scientific notation)
    num = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    
    # Matches:
    #   Image-12 [0.1, 0.2, 0.3, 0.4]
    #   Image 12 [0.1 0.2 0.3 0.4]
    #   **Image-12** [ 0.1 , 0.2 , 0.3 , 0.4 ]
    pattern = re.compile(
        rf'(?:\*\*)?Image[-\s]*([0-9]+)(?:\*\*)?\s*'
        rf'\[\s*({num})[\s,]+({num})[\s,]+({num})[\s,]+({num})\s*\]',
        re.IGNORECASE
    )

    results: List[Tuple[int, Tuple[float, float, float, float]]] = []
    for m in pattern.finditer(text):
        frame_idx = int(m.group(1))
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(2, 6))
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

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path_single, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    model_multi = llava.load(args.model_path_multi, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model_multi.to(dtype=torch.bfloat16)
    model_multi.config.model_dtype = torch.bfloat16

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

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
        multi_view_question = (
                    "Please provide the frame index and 2D bounding box coordinate "
                    f"of the region this sentence describes:\n{instance['query']}"
                )
        contents.append(Points(video_dict["world_coords_norm"]))
        for image_path in video_dict["frame_files"]:
            contents.append(Image(image_path))

        contents.append(multi_view_question)

        response = model_multi.generate_content(contents, generation_config=generation_config, use_depth=False)
        print(multi_view_question)
        print(response)
        print("-" * 100)

        grounded_rois_w_idx = parse_image_bboxes(response)

        if len(grounded_rois_w_idx) == 0 or grounded_rois_w_idx[-1][0] > 32:
            answer = instance.copy()
            answer["iou"] = 0
            answer["refined_iou"] = 0
            answer["overall_iou25"] = 0
            answer["overall_iou50"] = 0
            answer["overall_refined_iou25"] = 0
            answer["overall_refined_iou50"] = 0
            answer_all.append(answer)
            continue
        
        pred_frame_count = 0
        pred_box_corners_list = []
        for grounded_roi_w_idx in grounded_rois_w_idx:
            selected_frame = grounded_roi_w_idx[0] - 1
            grounded_roi = grounded_roi_w_idx[1]

            # Visualize grounded ROI on the selected frame
            frame_path = video_dict["frame_files"][selected_frame]
            output_dir = os.path.expanduser(args.output_dir) if hasattr(args, 'output_dir') else "./visualizations"
            os.makedirs(output_dir, exist_ok=True)
            # Create a unique filename based on instance info
            instance_id = instance.get("instance_id", f"instance_{len(answer_all)}")
            video_name = instance.get("video", "unknown").replace("/", "_")
            output_path = os.path.join(output_dir, f"{video_name}_{instance_id}_{pred_frame_count}_grounded_roi.png")

            # oracle_frame_path = instance["selected_frame"]["frame_path"]
            # oracle_image = PIL.Image.open(oracle_frame_path)
            # oracle_bbox = [instance["selected_frame"]["box"][0]/oracle_image.width, instance["selected_frame"]["box"][1]/oracle_image.height, instance["selected_frame"]["box"][2]/oracle_image.width, instance["selected_frame"]["box"][3]/oracle_image.height]

            # visualize_grounded_roi(oracle_frame_path, tuple(oracle_bbox), frame_path, tuple(grounded_roi), instance["query"], output_path)

            image = Image(video_dict["frame_files"][selected_frame], K=video_dict["image_intrinsic"].tolist())
            # PIL.Image.open(video_dict["frame_files"][selected_frame])
            question = "Detect the 3D bounding box of <mask>."
            # grounded_roi = [grounded_roi[0]*image.width, grounded_roi[1]*image.height, grounded_roi[2]*image.width, grounded_roi[3]*image.height]
            grounded_roi = [grounded_roi[0],grounded_roi[1],grounded_roi[2],grounded_roi[3]]
            mask = Mask("bbox", [grounded_roi])
            response = model.generate_content([image, question, mask], generation_config=generation_config)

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
                dets = [{"label": instance["query"], "box_3d": box_3d+box_rot_euler}]

                box_corners, box_faces = get_cuboid_verts_faces(box_3d, box_rot_mat)
                box_corners = box_corners.cpu().numpy() # .tolist()

                pred_box_corners = camera_to_world(box_corners[None], np.array(video_dict["poses"][selected_frame])[None])[0]
                gt_box_corners = get_3d_box_corners(instance["box"][:3], instance["box"][3:6])
                iou = box3d_iou(gt_box_corners, pred_box_corners)
                pred_box_corners_list.append(pred_box_corners)
                print(termcolor.colored(f"Pred Box Corners iou before refinement__{pred_frame_count}: {iou}", "yellow"))
            except:
                continue
            
            pred_frame_count += 1

        try:
            gt_box_corners = get_3d_box_corners(instance["box"][:3], instance["box"][3:6])

            proposals = scan2obj[instance["video"]]

            # ---- usage inside your loop ----
            proposal_corners_list = proposal_corners_from_list(proposals)

            best_j, best_score, ious_vs_best = pick_proposal_by_preds(
                pred_box_corners_list, proposal_corners_list, mode="sum"
            )

            if best_j is None:
                chosen_corners = None
            else:
                chosen_corners = proposal_corners_list[best_j]

            # GT is only for eval / printing
            gt_box_corners = get_3d_box_corners(instance["box"][:3], instance["box"][3:6])
            if chosen_corners is not None:
                eval_iou = box3d_iou(gt_box_corners, chosen_corners)
                print(termcolor.colored(
                    f"Chosen proposal idx={best_j} | score={best_score:.4f} | eval IoU vs GT={eval_iou:.4f}",
                    "red"
                ))
            refined_corners = chosen_corners
            refined_iou = eval_iou

            """
            # Precompute proposal corners once (faster + cleaner)
            proposal_corners_list = []
            for proposal in proposals:
                cur_bbox = proposal + [0, 0, 0]
                try:
                    cur_bbox = EulerDepthInstance3DBoxes(torch.tensor([cur_bbox], dtype=torch.float32))
                    proposal_corners = cur_bbox.corners[0].cpu().numpy()  # (8, 3)
                    proposal_corners_list.append(proposal_corners)
                except Exception as e:
                    print(f"Error in converting proposal to corners: {e}")
                    continue

            # pred_box_corners_list: (N, 8, 3) or list of (8, 3)
            refined_boxes_corners = []
            before_ious = []
            after_ious = []

            for pred_box_corners in pred_box_corners_list:
                iou_before = box3d_iou(gt_box_corners, pred_box_corners)

                # 1) IoU-based refinement: pick proposal that maximizes IoU(pred, proposal)
                max_iou = -1.0
                refined_corners = pred_box_corners
                for proposal_corners in proposal_corners_list:
                    cur_iou = box3d_iou(pred_box_corners, proposal_corners)
                    if cur_iou > max_iou:
                        max_iou = cur_iou
                        refined_corners = proposal_corners

                # 2) fallback to nearest-center proposal if all IoUs are 0 (or if no proposals)
                #    (match your previous "if not iou_refined" behavior)
                if (len(proposal_corners_list) == 0) or (max_iou <= 0.0):
                    pred_center = pred_box_corners.mean(axis=0)

                    min_dist = float("inf")
                    refined_corners_nn = None
                    for proposal_corners in proposal_corners_list:
                        proposal_center = proposal_corners.mean(axis=0)
                        cur_dist = np.linalg.norm(proposal_center - pred_center)
                        if cur_dist < min_dist:
                            min_dist = cur_dist
                            refined_corners_nn = proposal_corners

                    if refined_corners_nn is not None:
                        refined_corners = refined_corners_nn

                iou_after = box3d_iou(gt_box_corners, refined_corners)

                refined_boxes_corners.append(refined_corners)
                before_ious.append(iou_before)
                after_ious.append(iou_after)

            # Print summary
            print(termcolor.colored(
                f"Refinement over {len(pred_box_corners_list)} preds | "
                f"mean IoU: {np.mean(before_ious):.4f} -> {np.mean(after_ious):.4f} | "
                f"best IoU: {np.max(before_ious):.4f} -> {np.max(after_ious):.4f}",
                "yellow"
            ))

            # Optional: if you only care about the single best refined prediction:
            best_idx_before = int(np.argmax(before_ious))
            best_idx_after  = int(np.argmax(after_ious))
            print(termcolor.colored(
                f"Best pred idx (before): {best_idx_before}, IoU={before_ious[best_idx_before]:.4f} | "
                f"Best pred idx (after): {best_idx_after}, IoU={after_ious[best_idx_after]:.4f}",
                "yellow"
            ))
            """

            # if iou < 0.1:
            # vis_image = PIL.Image.open(video_dict["frame_files"][selected_frame])
            # pred_image, pred_topdown = vis_detection(vis_image, dets, instance["selected_frame"]["intrinsic"])
            # breakpoint()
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
            # pred_image, pred_topdown = vis_detection(vis_image, dets, instance["selected_frame"]["intrinsic"])
            print(termcolor.colored(f"Error parsing response , {e}", "blue"))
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
        default="/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA/runs/train/rvila-svila-mv-ground-v4",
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
        default="/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/RVILA/runs/eval/rebuttal_scanrefer_multiframe",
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
