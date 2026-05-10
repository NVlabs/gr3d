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
from scipy.optimize import linear_sum_assignment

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
import re

from typing import List, Tuple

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

def postprocess_2d_grounding(output, h, w, box_format="llava"):
    h = float(h)
    w = float(w)
    output = output.strip()
    if output.endswith("."):
        output = output[:-1]
    output = output.strip()
    output = output[1:-1]  # remove [ and ]
    output = output.split(",")
    assert len(output) == 4, f"output should have 4 elements, but got {output}"
    if "standard" in box_format:
        x1, y1, x2, y2 = (float(x.strip()) for x in output)
    elif "000" in box_format:
        x1, y1, x2, y2 = (float("0." + x.strip()) for x in output)
    else:
        # we don't know the format. try both
        try:
            x1, y1, x2, y2 = (float("0." + x.strip()) for x in output)
        except:
            x1, y1, x2, y2 = (float(x.strip()) for x in output)

    if "llava" in box_format:
        # NOTE: llava box format is on image coordinate AFTER square pad.

        # 1. convert to image coordinate
        n = max(w, h)
        x1 = x1 * n
        y1 = y1 * n
        x2 = x2 * n
        y2 = y2 * n

        # 2. convert to coordinate before padding
        x1 = x1 - (n - w) / 2
        y1 = y1 - (n - h) / 2
        x2 = x2 - (n - w) / 2
        y2 = y2 - (n - h) / 2

        return [x1, y1, x2, y2]
    else:
        return [x1 * w, y1 * h, x2 * w, y2 * h]


sys.path.append("/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/ovmono3d")
from cubercnn import util, vis
from scipy.spatial.transform import Rotation as R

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


def evaluate_one_query(pred_info, gt_info):
    pred_bboxes_count = len(pred_info)
    gt_bboxes_count = len(gt_info)

    if pred_bboxes_count == 0 and gt_bboxes_count == 0:
        return 1, 1
    if pred_bboxes_count == 0 or gt_bboxes_count == 0:
        return 0, 0

    # initialize true positives
    iou25_tp = 0
    iou50_tp = 0

    # initialize the cost matrix
    square_matrix_len = max(gt_bboxes_count, pred_bboxes_count)
    iou_matrix = np.zeros(shape=(square_matrix_len, square_matrix_len), dtype=np.float32)
    # TODO: convert to batch process
    for i, pred_box_corners in enumerate(pred_info):
        for j, gt_box_corners in enumerate(gt_info):
            iou_matrix[i, j] = box3d_iou(pred_box_corners, gt_box_corners)

    # apply matching algorithm
    row_idx, col_idx = linear_sum_assignment(iou_matrix * -1)

    # iterate matched pairs, check ious
    for i in range(pred_bboxes_count):
        iou = iou_matrix[row_idx[i], col_idx[i]]
        # calculate true positives
        if iou >= 0.25:
            iou25_tp += 1
        if iou >= 0.5:
            iou50_tp += 1

    # calculate precision, recall and f1-score for the current scene
    iou25_f1_score = 2 * iou25_tp / (pred_bboxes_count + gt_bboxes_count)
    iou50_f1_score = 2 * iou50_tp / (pred_bboxes_count + gt_bboxes_count)
    return iou25_f1_score, iou50_f1_score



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
        enable_incorrect_rotation=True,
    )

    # Prepare data dict
    # data_dict = generate_data_dict(args.omni3d_dataset_path, args.oracle_2d, args.mode)
    instances = json.load(open(os.path.expanduser(args.input_path)))

    # Prepare proposal
    with open(os.path.join("/lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/Video-3D-LLM_data/metadata", "scannet_val_pred_box.json")) as f:
        scan2obj = json.load(f)

    answer_all = []

    instances = instances[global_rank::world_size]
    for instance in tqdm(instances, total=len(instances), disable=global_rank != 0):

        pred_box_corners_list = []
        refined_box_corners_list = []
        gt_box_corners_list = []

        for _gt_box in instance["box"]:
            gt_box_corners = get_3d_box_corners(_gt_box[:3], _gt_box[3:])
            gt_box_corners_list.append(gt_box_corners)

        # Run multi-view model first to gorund 2D box
        video_dict = video_processor.process_3d_video(
            instance["video"],
            force_sample=True,
            frames_upbound=32,
        )

        contents = []
        if "query" not in instance:
            instance["query"] = instance["conversations"][0]["value"].replace("<image>Identify the object according to the following description.\n", "").replace("\nThere may be no corresponding object, or there may be one or more objects.", "")
        multi_view_question = f"Please provide the frame index and 2D bounding box coordinate of the region this sentence describes (there may be no corresponding object, or there may be one or more objects):\n{instance['query']}"
        contents.append(Points(video_dict["world_coords_norm"]))
        for image_path in video_dict["frame_files"]:
            contents.append(Image(image_path))
        
        # contents.append(multi_view_question)

        response = model_multi.generate_content(contents + [multi_view_question], generation_config=generation_config, use_depth=False)
        print(multi_view_question)
        print(response)
        print("-" * 100)

        grounded_rois = parse_image_bboxes(response)

        # filter out grounded rois that are not in the video
        grounded_rois = [roi for roi in grounded_rois if roi[0] <= 32]

        if len(grounded_rois) > 0:
            
            refined_grounded_rois = []
            if False:
                tracking_question = f"Find the {instance['query']}.  Please provide the 2D bounding box coordinates for ALL visible frames."
                response = model_multi.generate_content(contents + [tracking_question], generation_config=generation_config, use_depth=False)
                refined_grounded_rois = parse_image_bboxes(response)
                refined_grounded_rois = [roi for roi in refined_grounded_rois if roi[0] <= 32]
            if len(refined_grounded_rois) > 0:
                grounded_rois = refined_grounded_rois

            for selected_frame_id, grounded_roi in grounded_rois:
                real_selected_frame_id = selected_frame_id - 1

                image = PIL.Image.open(video_dict["frame_files"][real_selected_frame_id])
                grounded_roi = [grounded_roi[0]*image.width, grounded_roi[1]*image.height, grounded_roi[2]*image.width, grounded_roi[3]*image.height]

                # refine again
                if False:
                    refine_question = f"Please provide the bounding box coordinate of the region this sentence describes: {instance['query']}"
                    response = model.generate_content([image, refine_question], generation_config=generation_config)
                    try:
                        refined_roi = postprocess_2d_grounding(response, image.height, image.width)
                    except:
                        refined_roi = grounded_roi
                    print(f"RoI before refined: {grounded_roi}, RoI after refined: {refined_roi}")

                question = "Detect the 3D bounding box of <mask>."
                mask = Mask("bbox", [grounded_roi + [image.height, image.width]])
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
                    # center_2D_x, center_2D_y = project_3d_to_2d(
                    #     box_center[0], box_center[1], box_center[2], np.array(instance["intrinsic"])
                    # )
                    
                    pred_box_corners = camera_to_world(box_corners[None], np.array(video_dict["poses"][real_selected_frame_id])[None])[0]
                    
                    # iou = box3d_iou(gt_box_corners, pred_box_corners)

                    # do propodal refinement
                    proposals = scan2obj[instance["video"]]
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
                    # refined_iou = box3d_iou(gt_box_corners, refined_corners)
                    # print(f"Before Refined IoU: {iou}, After Refined IoU: {refined_iou}")

                    pred_box_corners_list.append(pred_box_corners)
                    refined_box_corners_list.append(refined_corners)


                except Exception as e:
                    print(f"Error parsing response for image {video_dict['frame_files'][real_selected_frame_id]}, {e}")
                    print(response)
                    pass

        
        iou25_f1_score, iou50_f1_score = evaluate_one_query(pred_box_corners_list, gt_box_corners_list)
        refined_iou25_f1_score, refined_iou50_f1_score = evaluate_one_query(refined_box_corners_list, gt_box_corners_list)

        print(f"IoU 25: {iou25_f1_score}, IoU 50: {iou50_f1_score}, Refined IoU 25: {refined_iou25_f1_score}, Refined IoU 50: {refined_iou50_f1_score}")

        answer = instance.copy()
        answer["pred_box_corners"] = [pred_box_corners.tolist() for pred_box_corners in pred_box_corners_list]
        answer["gt_box_corners"] = [gt_box_corners.tolist() for gt_box_corners in gt_box_corners_list]
        answer["refined_box_corners"] = [refined_box_corners.tolist() for refined_box_corners in refined_box_corners_list]
        answer["overall_iou25_f1"] = iou25_f1_score
        answer["overall_iou50_f1"] = iou50_f1_score
        answer["overall_refined_iou25_f1"] = refined_iou25_f1_score
        answer["overall_refined_iou50_f1"] = refined_iou50_f1_score
        answer_all.append(answer)



    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            iou_25_f1_all = []
            iou_50_f1_all = []
            refined_iou_25_f1_all = []
            refined_iou_50_f1_all = []
            for instance in answer_all:
                iou_25_f1_all.append(instance["overall_iou25_f1"])
                iou_50_f1_all.append(instance["overall_iou50_f1"])
                refined_iou_25_f1_all.append(instance["overall_refined_iou25_f1"])
                refined_iou_50_f1_all.append(instance["overall_refined_iou50_f1"])

            print(f"Mean AP IoU 25: {sum(iou_25_f1_all) / len(iou_25_f1_all)}")
            print(f"Mean AP IoU 50: {sum(iou_50_f1_all) / len(iou_50_f1_all)}")
            print(f"Mean Refined AP IoU 25: {sum(refined_iou_25_f1_all) / len(refined_iou_25_f1_all)}")
            print(f"Mean Refined AP IoU 50: {sum(refined_iou_50_f1_all) / len(refined_iou_50_f1_all)}")

        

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
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/train/rvila-dev-Apr13-all",
    )
    parser.add_argument(
        "--model-path-multi",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/train/rvila-dev-Apr13-all",
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--input-path",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_dataefficientml/camera/Video-3D-LLM_data/processed/multi3drefer_val_rvila_style.json",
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
    parser.add_argument("--oracle-2d", type=str, default="gt", choices=["gt", "gdino"])
    parser.add_argument("--mode", type=str, default="base", choices=["base", "novel"])
    args = parser.parse_args()

    eval_model(args)