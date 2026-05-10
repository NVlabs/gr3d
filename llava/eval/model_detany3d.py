import argparse
import itertools
import json
import os, sys
import re
from collections import defaultdict
from typing import List, Dict, Any

import numpy as np
import PIL
import torch
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
from detectron2.structures import BoxMode

import llava
from llava import conversation as clib
from llava.eval.ovmono3d_utils.eval_utils import (
    generate_data_dict,
    get_cuboid_verts_faces,
    project_3d_to_2d,
    visualize_answer,
    xywh_to_xyxy,
    match_boxes,
    computeiou,
)
from llava.media import Mask
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation

sys.path.append("/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/ovmono3d")
from cubercnn import util, vis


def is_ignore(anno, filter_settings, image_height):

    ignore = anno["behind_camera"] 
    ignore |= (not bool(anno["valid3D"]))

    if ignore:
        return ignore

    ignore |= anno["dimensions"][0] <= 0
    ignore |= anno["dimensions"][1] <= 0
    ignore |= anno["dimensions"][2] <= 0
    ignore |= anno["center_cam"][2] > filter_settings["max_depth"]
    ignore |= (anno["lidar_pts"] == 0)
    ignore |= (anno["segmentation_pts"] == 0)
    ignore |= (anno["depth_error"] > 0.5)
    
    # tightly annotated 2D boxes are not always available.
    if filter_settings["modal_2D_boxes"] and "bbox2D_tight" in anno and anno["bbox2D_tight"][0] != -1:
        bbox2D =  BoxMode.convert(anno["bbox2D_tight"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    # truncated projected 2D boxes are also not always available.
    elif filter_settings["trunc_2D_boxes"] and "bbox2D_trunc" in anno and not np.all([val==-1 for val in anno["bbox2D_trunc"]]):
        bbox2D =  BoxMode.convert(anno["bbox2D_trunc"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    # use the projected 3D --> 2D box, which requires a visible 3D cuboid.
    elif "bbox2D_proj" in anno:
        bbox2D =  BoxMode.convert(anno["bbox2D_proj"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    else:
        bbox2D = anno["bbox"]

    ignore |= bbox2D[3] <= filter_settings["min_height_thres"]*image_height
    ignore |= bbox2D[3] >= filter_settings["max_height_thres"]*image_height
        
    ignore |= (anno["truncation"] >=0 and anno["truncation"] >= filter_settings["truncation_thres"])
    ignore |= (anno["visibility"] >= 0 and anno["visibility"] <= filter_settings["visibility_thres"])
    
    if "ignore_names" in filter_settings:
        ignore |= anno["category_name"] in filter_settings["ignore_names"]

    return ignore


def gather_results(local_results: Dict, rank: int, world_size: int) -> Dict:
    """Gather results from all GPUs"""
    gathered_results = [None] * world_size
    torch.distributed.all_gather_object(gathered_results, local_results)
    
    if rank == 0:
        # Merge all results
        merged_results = {
            'aps': [],
            'class_wise_iou': {},
            'class_wise_error': {},
            'num_dontcare': 0,
            'processed_count': 0
        }
        
        for result in gathered_results:
            merged_results['aps'].extend(result['aps'])
            merged_results['num_dontcare'] += result['num_dontcare']
            merged_results['processed_count'] += result['processed_count']
            
            # Merge class-wise results
            for class_name, ious in result['class_wise_iou'].items():
                if class_name not in merged_results['class_wise_iou']:
                    merged_results['class_wise_iou'][class_name] = []
                merged_results['class_wise_iou'][class_name].extend(ious)
            
            for gt_class, pred_classes in result['class_wise_error'].items():
                if gt_class not in merged_results['class_wise_error']:
                    merged_results['class_wise_error'][gt_class] = {}
                for pred_class, errors in pred_classes.items():
                    if pred_class not in merged_results['class_wise_error'][gt_class]:
                        merged_results['class_wise_error'][gt_class][pred_class] = []
                    merged_results['class_wise_error'][gt_class][pred_class].extend(errors)
        
        return merged_results
    return None



def build_data_dict(dataset_name, eval_mode="gt_all"):
    if dataset_name == "kitti":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/KITTI_test.json"
    elif dataset_name == "nuscenes":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/nuScenes_test.json"
    elif dataset_name == "arkit":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/ARKitScenes_test.json"
    elif dataset_name == "hypersim":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/Hypersim_test.json"
    elif dataset_name == "objectron":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/Objectron_test.json"
    elif dataset_name == "sunrgbd":
        json_name = "/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/omni3d_jsonfiles/SUNRGBD_test.json"
    else: 
        raise NotImplementedError
        
    with open(json_name, 'r') as f:
        list_dict = json.load(f)
    
    def make_defaultdict_list():
        return defaultdict(list)
    gt_dicts = defaultdict(make_defaultdict_list)
    pred_dicts = defaultdict(make_defaultdict_list)

    for image in list_dict['images']:
        pred_dicts[image['id']]['image'] = image

    for annotation in list_dict['annotations']:
        filter_settings = {
            "visibility_thres": 0.33333333,
            "truncation_thres": 0.33333333,
            "min_height_thres": 0.0625,
            "max_depth": 100000000.0,        
            "category_names": None,  # Will be set based on category_path
            "ignore_names": ["dontcare", "ignore", "void"],
            "trunc_2D_boxes": True,
            "modal_2D_boxes": False,
            "max_height_thres": 1.5,
        }
        
        # Filter based on visibility and truncation
        if is_ignore(annotation, filter_settings, pred_dicts[annotation["image_id"]]["image"]["height"]):
            continue

        gt_dicts[annotation['image_id']]['bbox2D_proj'].append(annotation['bbox2D_proj'])
        gt_dicts[annotation['image_id']]['annotations'].append(annotation)

    # Prepare evaluation data based on mode
    num_total = 0
    if eval_mode == "gt_all":
        for k in gt_dicts.keys():
            pred_dicts[k]['target_regions'] = gt_dicts[k]['bbox2D_proj']
            pred_dicts[k]['annotations'] = gt_dicts[k]['annotations']
            num_total += len(pred_dicts[k]['annotations'])

    elif eval_mode in ["gdino", "matched_gt"]:
        if dataset_name == "kitti":
            with open('/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/data/omni3d_jsonfiles/gdino_kitti_base_oracle_2d.json', 'r') as f:
                predictions = json.load(f)
        elif dataset_name == "nuscenes":
            with open('/lustre/fsw/portfolios/nvr/users/hyoungseobp/workspace/rvila/data/data/omni3d_jsonfiles/gdino_nuscenes_base_oracle_2d.json', 'r') as f:
                predictions = json.load(f)
        else:
            raise NotImplementedError
        
        for i, pred in enumerate(predictions):
            cur_img_id = pred['image_id']
            # Process predictions...
            for instance in pred['instances']:
                instance['bbox'] = xywh_to_xyxy(instance['bbox'])
                if instance['score'] >= 0.25:
                    pred_dicts[cur_img_id]['instances'].append(instance)
                    pred_dicts[cur_img_id]['bbox2D_pred'].append(instance['bbox'])
            
            if len(pred_dicts[cur_img_id]['instances']) == 0:
                pred_dicts[cur_img_id]['instances'] = pred['instances'][:10]
                pred_dicts[cur_img_id]['bbox2D_pred'] = [instance['bbox'] for instance in pred['instances'][:10]]
            
            matched_boxes, _, _ = match_boxes(pred_dicts[cur_img_id]['bbox2D_pred'], gt_dicts[cur_img_id]['bbox2D_proj'])
            
            if eval_mode == 'gdino':
                for match in matched_boxes:
                    pred_dicts[cur_img_id]['target_regions'].append(pred_dicts[cur_img_id]['instances'][match[0]]['bbox']) 
                    pred_dicts[cur_img_id]['annotations'].append(gt_dicts[cur_img_id]['annotations'][match[1]])
            else:  # matched_gt
                for match in matched_boxes:
                    pred_dicts[cur_img_id]['target_regions'].append(gt_dicts[cur_img_id]['annotations'][match[1]]['bbox2D_proj'])
                    pred_dicts[cur_img_id]['annotations'].append(gt_dicts[cur_img_id]['annotations'][match[1]])
        
        for k in pred_dicts.keys():
            num_total += len(pred_dicts[k]['annotations'])
    
    # Filter keys with actual work
    work_keys = [k for k in pred_dicts.keys() if len(pred_dicts[k]['annotations']) > 0]
    
    # Convert defaultdicts to regular dicts for safe pickling/broadcasting
    pred_dicts_regular = {k: dict(v) for k, v in pred_dicts.items()}
    gt_dicts_regular = {k: dict(v) for k, v in gt_dicts.items()}
    
    data_dict = {
        'pred_dicts': pred_dicts_regular,
        'gt_dicts': gt_dicts_regular,
        'work_keys': work_keys,
        'num_total': num_total
    }

    return data_dict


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
    data_dict = build_data_dict(args.dataset_name, args.oracle_2d)
    pred_dicts = data_dict['pred_dicts']
    gt_dicts = data_dict['gt_dicts']
    work_keys = data_dict['work_keys']
    num_total = data_dict['num_total']

    ap_thres_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.60, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.99]

    local_keys = work_keys[global_rank::world_size]
    print(f"Global rank: {global_rank}, local images: {len(local_keys)} / {len(data_dict['work_keys'])}")

    local_results = {
        'aps': [],
        'class_wise_iou': {},
        'class_wise_error': {},
        'num_dontcare': 0,
        'processed_count': 0
    }

    for k in tqdm(local_keys, total=len(local_keys), desc="Processing images", disable=global_rank != 0):

        dets = [] 
        gt_dets = []
        nm_gt_dets = []
        ious = []
        matched_gt_id = []

        image_info = pred_dicts[k]['image']
        annotations = pred_dicts[k]['annotations']
        target_regions = pred_dicts[k]['target_regions']
        K = image_info['K']

        image_path = os.path.join(args.omni3d_dataset_path, image_info['file_path'])
        filename = os.path.basename(image_path).split('.')[0]

        # Skip if file doesn't exist
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue

        image = PIL.Image.open(image_path)
        width, height = image.size

        for target_region, annotation in zip(target_regions, annotations):
            local_results['processed_count'] += 1
            
            if annotation['category_name'].lower() != 'dontcare':
                try:
                    bbox2d = target_region
                    question = "Detect the 3D bounding box of <mask>."
                    mask = Mask("bbox", [bbox2d + [height, width]])
                    
                    media_objects = [image, question, mask]
                    
                    # Model inference
                    response = model.generate_content(media_objects, generation_config=generation_config)
                    
                    # Parse response
                    pattern = (
                        r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
                    )
                    match = re.search(pattern, response.strip())
                    if not match:
                        raise ValueError("Pattern not matched.")

                    center_str, dim_str, rot_str, alt, label = match.groups()
                    box_center = [float(x) for x in center_str.split(",")]
                    box_dimension = [float(x) for x in dim_str.split(",")][2::-1]
                    box_rot_euler = [float(x) for x in rot_str.split(",")]
                    box_rot_mat = SR.from_euler("xyz", box_rot_euler, degrees=True).as_matrix()

                    dets.append(
                        {
                            "category_name": alt,
                            "bbox2D": bbox2d,
                            "center_cam": box_center,
                            "dimensions": box_dimension,
                            "R": box_rot_mat.tolist(),
                        }
                    )
                    pred_bbox3D = util.mesh_cuboid(box_center+box_dimension, box_rot_mat, color=[0,0,0]).verts_padded()[0].tolist()

                    # Compute IoU
                    matched_gt_id.append(annotation['id'])
                    gt_bbox_2d = annotation['bbox2D_proj']
                    gt_box_center = annotation['center_cam']
                    gt_box_dimension = annotation['dimensions']
                    gt_alt = annotation['category_name']
                    gt_box_rot_mat = annotation['R_cam']
                    
                    gt_dets.append(
                        {
                            "category_name": gt_alt,
                            "bbox2D": gt_bbox_2d,
                            "center_cam": gt_box_center,
                            "dimensions": gt_box_dimension,
                            "R": gt_box_rot_mat,
                            "bbox3D": annotation['bbox3D_cam']
                        }
                    )

                    iou, ap = computeiou(pred_bbox3D, annotation['bbox3D_cam'], ap_thres_list)
                    ious.append(iou)

                    # Store results based on classification accuracy
                    if gt_alt.lower() == alt.lower() or args.class_agnostic:
                        local_results['aps'].append(torch.tensor(ap))
                        # Class-wise tracking
                        if alt.lower() not in local_results['class_wise_iou']:
                            local_results['class_wise_iou'][alt.lower()] = []
                        local_results['class_wise_iou'][alt.lower()].append(torch.tensor(ap))
                    else:
                        local_results['aps'].append(torch.zeros_like(torch.tensor(ap)))
                        if gt_alt.lower() not in local_results['class_wise_error']:
                            local_results['class_wise_error'][gt_alt.lower()] = {}
                        if alt.lower() not in local_results['class_wise_error'][gt_alt.lower()]:
                            local_results['class_wise_error'][gt_alt.lower()][alt.lower()] = []
                        local_results['class_wise_error'][gt_alt.lower()][alt.lower()].append(iou)

                except Exception as e:
                    print(f"Error processing image {image_path}: {e}")
                    continue
            else:
                local_results['num_dontcare'] += 1
        
        # Handle unmatched ground truth
        for annotation_gt in gt_dicts[k]['annotations']:
            if annotation_gt['id'] not in matched_gt_id:
                nm_gt_bbox_2d = annotation_gt['bbox2D_proj']
                nm_gt_box_center = annotation_gt['center_cam']
                nm_gt_box_dimension = annotation_gt['dimensions']
                nm_gt_alt = annotation_gt['category_name']
                nm_gt_box_rot_mat = annotation_gt['R_cam']
                nm_gt_dets.append(
                    {
                        "category_name": nm_gt_alt,
                        "bbox2D": nm_gt_bbox_2d,
                        "center_cam": nm_gt_box_center,
                        "dimensions": nm_gt_box_dimension,
                        "R": nm_gt_box_rot_mat,
                        "bbox3D": annotation['bbox3D_cam']
                    }
                )

    if dist.size() > 1:
        merged_results = gather_results(local_results, global_rank, world_size)
    else:
        merged_results = local_results

    # Print final results (only on rank 0)
    if global_rank == 0 and merged_results is not None:
        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)

        num_annot = len(merged_results['aps'])
        ap_dict = {}
        print_aps = ''
        if num_annot > 0:
            ap_total = sum(merged_results['aps']).tolist()
            for ap, ap_thres in zip(ap_total, ap_thres_list):
                print_aps += 'AP@{}: {:.4f}   '.format(int(ap_thres*100), ap/num_annot)
                ap_dict[int(ap_thres)] = ap/num_annot
        
        avg_ap_threshold_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        avg_ap_list = []
        for ap_thres in avg_ap_threshold_list:
            avg_ap_list.append(ap_dict[int(ap_thres)])
        print(f"Average AP: {sum(avg_ap_list) / len(avg_ap_list)}")
        print_aps += "mAP: {:.4f}".format(sum(avg_ap_list) / len(avg_ap_list))

        print(f"Final Results:")
        print(f"{num_annot + merged_results['num_dontcare']} / {num_total} evaluated")
        print(f"Valid annotations: {num_annot}")
        print(f"Don't care annotations: {merged_results['num_dontcare']}")
        print(print_aps)
        
        # Save detailed results
        results_file = os.path.join(output_dir, args.dataset_name, 'evaluation_results.json')
        with open(results_file, 'w') as f:
            json.dump({
                'num_annotations': num_annot,
                'num_dontcare': merged_results['num_dontcare'],
                'num_total': num_total,
                'ap_results': print_aps,
                'class_wise_iou': {k: len(v) for k, v in merged_results['class_wise_iou'].items()},
                'class_wise_error': {k: {kk: len(vv) for kk, vv in v.items()} for k, v in merged_results['class_wise_error'].items()}
            }, f, indent=2)
        
        print(f"Results saved to {results_file}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default="~/shared_runs/train/RVILA-8B-Points-v0-sft-rerun/checkpoint-12145/",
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
        default="runs/eval/sanity-Sep3-detany3d/detany3d",
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--class-agnostic", type=bool, default=True)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dataset", type=str, default="coco")
    parser.add_argument("--prompt_type", type=str, default="bbox")
    parser.add_argument("--oracle-2d", type=str, default="gt_all", choices=["gt_all"])
    parser.add_argument("--mode", type=str, default="base", choices=["base", "novel"])
    parser.add_argument("--dataset-name", type=str, default="kitti")
    args = parser.parse_args()

    eval_model(args)