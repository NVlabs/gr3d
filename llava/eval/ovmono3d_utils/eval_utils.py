import json
import os
import sys
from collections import defaultdict
import glob

import cv2
import numpy as np
import torch
from detectron2.structures import BoxMode
from scipy.spatial.transform import Rotation as SR
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

MAX_DTS_CROSS_GTS_FOR_IOU3D = 0

# Paths are relative to the omni3d_root configured in configs/eval/omni3d.yaml
# (or the OMNI3D_DATA_ROOT env var). Only the keys are used for the @all@gt path;
# values are joined with omni3d_root in the gdino/cube oracle branches.
ALL_DATASET_PATHS = {
    "KITTI_test": "Omni3D/KITTI_test.json",
    "ARKitScenes_test": "Omni3D/ARKitScenes_test.json",
    "SUNRGBD_test": "Omni3D/SUNRGBD_test.json",
    "Objectron_test": "Omni3D/Objectron_test.json",
    "nuScenes_test": "Omni3D/nuScenes_test.json",
    "Hypersim_test": "Omni3D/Hypersim_test.json",
}


NOVEL_DATASET_PATHS = {
    "KITTI_test_novel": "Omni3D/gdino_kitti_novel_oracle_2d.json",
    "ARKitScenes_test_novel": "Omni3D/gdino_arkitscenes_novel_oracle_2d.json",
    "SUNRGBD_test_novel": "Omni3D/gdino_sunrgbd_novel_oracle_2d.json",
}

BASE_DATASET_PATHS = {
    "nuScenes_test": "Omni3D/gdino_nuscenes_base_oracle_2d.json",
    "ARKitScenes_test": "Omni3D/gdino_arkitscenes_base_oracle_2d.json",
    "KITTI_test": "Omni3D/gdino_kitti_base_oracle_2d.json",
    "Objectron_test": "Omni3D/gdino_objectron_base_oracle_2d.json",
    "SUNRGBD_test": "Omni3D/gdino_sunrgbd_base_oracle_2d.json",
    "Hypersim_test": "Omni3D/gdino_hypersim_base_oracle_2d.json",
}

SUN_CLASSES = [
    'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookcase', 'picture', 'counter', 'blinds',
    'desk', 'shelves', 'curtain', 'dresser', 'pillow',
    'mirror', 'floor mat', 'clothes', 'books', 'refrigerator', 'television',
    'stationery', 'towel', 'shower curtain', 'box', 'board',
    'person', 'night stand', 'toilet', 'sink', 'lamp', 'bathtub',
    'bag'
]

BASE_CLASSES = [
    "chair",
    "table",
    "cabinet",
    "car",
    "lamp",
    "books",
    "sofa",
    "pedestrian",
    "picture",
    "window",
    "pillow",
    "truck",
    "door",
    "blinds",
    "sink",
    "shelves",
    "television",
    "shoes",
    "cup",
    "bottle",
    "bookcase",
    "laptop",
    "desk",
    "cereal box",
    "floor mat",
    "traffic cone",
    "mirror",
    "barrier",
    "counter",
    "camera",
    "bicycle",
    "toilet",
    "bus",
    "bed",
    "refrigerator",
    "trailer",
    "box",
    "oven",
    "clothes",
    "van",
    "towel",
    "motorcycle",
    "night stand",
    "stove",
    "machine",
    "stationery",
    "bathtub",
    "cyclist",
    "curtain",
    "bin",
]
NOVEL_CLASSES = [
    "monitor",
    "bag",
    "dresser",
    "board",
    "printer",
    "keyboard",
    "painting",
    "drawers",
    "microwave",
    "computer",
    "kitchen pan",
    "potted plant",
    "tissues",
    "rack",
    "tray",
    "toys",
    "phone",
    "podium",
    "cart",
    "soundsystem",
    "fireplace",
    "tram",
]
CATEGORY_META = {
    "_comment": "97 classes",
    "thing_classes": [
        "pedestrian",
        "car",
        "dontcare",
        "cyclist",
        "van",
        "truck",
        "tram",
        "person",
        "traffic cone",
        "barrier",
        "motorcycle",
        "bicycle",
        "bus",
        "trailer",
        "books",
        "bottle",
        "camera",
        "cereal box",
        "chair",
        "cup",
        "laptop",
        "shoes",
        "towel",
        "blinds",
        "window",
        "lamp",
        "shelves",
        "mirror",
        "sink",
        "cabinet",
        "bathtub",
        "door",
        "toilet",
        "desk",
        "box",
        "bookcase",
        "picture",
        "table",
        "counter",
        "bed",
        "night stand",
        "dresser",
        "pillow",
        "sofa",
        "television",
        "floor mat",
        "curtain",
        "clothes",
        "stationery",
        "refrigerator",
        "board",
        "kitchen pan",
        "bin",
        "stove",
        "microwave",
        "plates",
        "bowl",
        "oven",
        "vase",
        "faucet",
        "tissues",
        "machine",
        "printer",
        "monitor",
        "podium",
        "cart",
        "projector",
        "electronics",
        "computer",
        "air conditioner",
        "drawers",
        "coffee maker",
        "toaster",
        "potted plant",
        "painting",
        "bag",
        "tray",
        "keyboard",
        "blanket",
        "rack",
        "phone",
        "mouse",
        "fire extinguisher",
        "toys",
        "ladder",
        "fan",
        "glass",
        "clock",
        "toilet paper",
        "closet",
        "fume hood",
        "utensils",
        "soundsystem",
        "shower curtain",
        "remote",
        "pen",
        "fireplace",
    ],
    "thing_dataset_id_to_contiguous_id": {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "10": 10,
        "11": 11,
        "12": 12,
        "13": 13,
        "14": 14,
        "15": 15,
        "16": 16,
        "17": 17,
        "18": 18,
        "19": 19,
        "20": 20,
        "21": 21,
        "22": 22,
        "23": 23,
        "24": 24,
        "25": 25,
        "26": 26,
        "27": 27,
        "28": 28,
        "29": 29,
        "30": 30,
        "31": 31,
        "32": 32,
        "33": 33,
        "34": 34,
        "35": 35,
        "36": 36,
        "37": 37,
        "38": 38,
        "39": 39,
        "40": 40,
        "41": 41,
        "42": 42,
        "43": 43,
        "44": 44,
        "45": 45,
        "46": 46,
        "47": 47,
        "48": 48,
        "49": 49,
        "50": 50,
        "51": 51,
        "52": 52,
        "53": 53,
        "54": 54,
        "55": 55,
        "56": 56,
        "57": 57,
        "58": 58,
        "59": 59,
        "60": 60,
        "61": 61,
        "62": 62,
        "63": 63,
        "64": 64,
        "65": 65,
        "66": 66,
        "67": 67,
        "68": 68,
        "69": 69,
        "70": 70,
        "71": 71,
        "72": 72,
        "73": 73,
        "74": 74,
        "75": 75,
        "76": 76,
        "77": 77,
        "78": 78,
        "79": 79,
        "80": 80,
        "81": 81,
        "82": 82,
        "83": 83,
        "84": 84,
        "85": 85,
        "86": 86,
        "87": 87,
        "88": 88,
        "89": 89,
        "90": 90,
        "91": 91,
        "92": 92,
        "94": 93,
        "95": 94,
        "96": 95,
        "97": 96,
    },
}
TEST_BASE = ("SUNRGBD_test", "Hypersim_test", "ARKitScenes_test", "Objectron_test", "KITTI_test", "nuScenes_test")
TEST_NOVEL = ("SUNRGBD_test_novel", "ARKitScenes_test_novel", "KITTI_test_novel")
TEST_ALL = ("SUNRGBD_test", "Hypersim_test", "ARKitScenes_test", "Objectron_test", "KITTI_test", "nuScenes_test")

from llava.eval.ovmono3d_utils import _bootstrap  # noqa: F401  (sets sys.path for cubercnn)
from cubercnn import util, vis
from scipy.spatial.transform import Rotation as R


def get_omni3d_categories(dataset="omni3d"):
    """
    Returns the Omni3D categories for dataset
    Args:
        dataset: str
    Returns:
        cats: set of strings with category names
    """

    if dataset == "omni3d":
        cats = set(
            {
                "chair",
                "table",
                "cabinet",
                "car",
                "lamp",
                "books",
                "sofa",
                "pedestrian",
                "picture",
                "window",
                "pillow",
                "truck",
                "door",
                "blinds",
                "sink",
                "shelves",
                "television",
                "shoes",
                "cup",
                "bottle",
                "bookcase",
                "laptop",
                "desk",
                "cereal box",
                "floor mat",
                "traffic cone",
                "mirror",
                "barrier",
                "counter",
                "camera",
                "bicycle",
                "toilet",
                "bus",
                "bed",
                "refrigerator",
                "trailer",
                "box",
                "oven",
                "clothes",
                "van",
                "towel",
                "motorcycle",
                "night stand",
                "stove",
                "machine",
                "stationery",
                "bathtub",
                "cyclist",
                "curtain",
                "bin",
            }
        )
        assert len(cats) == 50
    elif dataset == "omni3d_in":
        cats = set(
            {
                "stationery",
                "sink",
                "table",
                "floor mat",
                "bottle",
                "bookcase",
                "bin",
                "blinds",
                "pillow",
                "bicycle",
                "refrigerator",
                "night stand",
                "chair",
                "sofa",
                "books",
                "oven",
                "towel",
                "cabinet",
                "window",
                "curtain",
                "bathtub",
                "laptop",
                "desk",
                "television",
                "clothes",
                "stove",
                "cup",
                "shelves",
                "box",
                "shoes",
                "mirror",
                "door",
                "picture",
                "lamp",
                "machine",
                "counter",
                "bed",
                "toilet",
            }
        )
        assert len(cats) == 38
    elif dataset == "omni3d_out":
        cats = set(
            {
                "cyclist",
                "pedestrian",
                "trailer",
                "bus",
                "motorcycle",
                "car",
                "barrier",
                "truck",
                "van",
                "traffic cone",
                "bicycle",
            }
        )
        assert len(cats) == 11
    elif dataset in ["SUNRGBD_train", "SUNRGBD_val", "SUNRGBD_test"]:
        cats = set(
            {
                "bicycle",
                "books",
                "bottle",
                "chair",
                "cup",
                "laptop",
                "shoes",
                "towel",
                "blinds",
                "window",
                "lamp",
                "shelves",
                "mirror",
                "sink",
                "cabinet",
                "bathtub",
                "door",
                "toilet",
                "desk",
                "box",
                "bookcase",
                "picture",
                "table",
                "counter",
                "bed",
                "night stand",
                "pillow",
                "sofa",
                "television",
                "floor mat",
                "curtain",
                "clothes",
                "stationery",
                "refrigerator",
                "bin",
                "stove",
                "oven",
                "machine",
            }
        )
        assert len(cats) == 38
    elif dataset in ["Hypersim_train", "Hypersim_val"]:
        cats = set(
            {
                "books",
                "chair",
                "towel",
                "blinds",
                "window",
                "lamp",
                "shelves",
                "mirror",
                "sink",
                "cabinet",
                "bathtub",
                "door",
                "toilet",
                "desk",
                "box",
                "bookcase",
                "picture",
                "table",
                "counter",
                "bed",
                "night stand",
                "pillow",
                "sofa",
                "television",
                "floor mat",
                "curtain",
                "clothes",
                "stationery",
                "refrigerator",
            }
        )
        assert len(cats) == 29
    elif dataset == "Hypersim_test":
        # Hypersim test annotation does not contain toilet
        cats = set(
            {
                "books",
                "chair",
                "towel",
                "blinds",
                "window",
                "lamp",
                "shelves",
                "mirror",
                "sink",
                "cabinet",
                "bathtub",
                "door",
                "desk",
                "box",
                "bookcase",
                "picture",
                "table",
                "counter",
                "bed",
                "night stand",
                "pillow",
                "sofa",
                "television",
                "floor mat",
                "curtain",
                "clothes",
                "stationery",
                "refrigerator",
            }
        )
        assert len(cats) == 28
    elif dataset in ["ARKitScenes_train", "ARKitScenes_val", "ARKitScenes_test"]:
        cats = set(
            {
                "table",
                "bed",
                "sofa",
                "television",
                "refrigerator",
                "chair",
                "oven",
                "machine",
                "stove",
                "shelves",
                "sink",
                "cabinet",
                "bathtub",
                "toilet",
            }
        )
        assert len(cats) == 14
    elif dataset in ["Objectron_train", "Objectron_val", "Objectron_test"]:
        cats = set({"bicycle", "books", "bottle", "camera", "cereal box", "chair", "cup", "laptop", "shoes"})
        assert len(cats) == 9
    elif dataset in ["KITTI_train", "KITTI_val", "KITTI_test"]:
        cats = set({"pedestrian", "car", "cyclist", "van", "truck"})
        assert len(cats) == 5
    elif dataset in ["nuScenes_train", "nuScenes_val", "nuScenes_test"]:
        cats = set({"pedestrian", "car", "truck", "traffic cone", "barrier", "motorcycle", "bicycle", "bus", "trailer"})
        assert len(cats) == 9
    else:
        raise ValueError("%s dataset is not registered." % (dataset))

    return cats


def visualize_answer(answer, vis_path):
    im = util.imread(answer["image_path"])
    im_2d = im.copy()  # for drawing 2D boxes separately
    K = np.array(answer["K"])
    meshes = []
    meshes_text = []

    if len(answer["instances"]) > 0:
        for idx, det in enumerate(answer["instances"]):
            dimensions = [det["dimensions"][0], det["dimensions"][1], det["dimensions"][2]]  # already in whl
            bbox3D = det["center_cam"] + dimensions
            color = [c / 255.0 for c in util.get_color(idx)]

            box_mesh = util.mesh_cuboid(bbox3D, det["R"], color=color)
            meshes.append(box_mesh)
            meshes_text.append(f'{det["category_name"]}')

            # 2D bounding box. If `user_input` is set, draw red without label
            # (the box was supplied by the user, e.g. region-prompted mode).
            x1, y1, x2, y2 = map(int, det["bbox2D"])
            if det.get("user_input", False):
                cv2.rectangle(im_2d, (x1, y1), (x2, y2), (0, 0, 255), 2)
            else:
                cv2.rectangle(im_2d, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    im_2d, det["category_name"], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )

    save_path = os.path.join(vis_path, "visualize", answer["dataset_name"], f"{answer['image_id']}.jpg")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if len(meshes) > 0:
        im_drawn_rgb, im_topdown, _ = vis.draw_scene_view(
            im, K, meshes, text=meshes_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
        )
        im_concat = np.concatenate((im_2d, im_drawn_rgb, im_topdown), axis=1)
        util.imwrite(im_concat, save_path)
    else:
        util.imwrite(im, save_path)


def project_3d_to_2d(X, Y, Z, K):
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    x = (fx * X) / Z + cx
    y = (fy * Y) / Z + cy
    return x, y


def compute_2d_iou(box1, box2):
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def match_boxes(pred_boxes, gt_boxes, iou_threshold=0.5):
    num_preds = len(pred_boxes)
    num_gts = len(gt_boxes)
    cost_matrix = np.zeros((num_preds, num_gts))

    # Build cost matrix as 1 - IoU
    for i, pred in enumerate(pred_boxes):
        for j, gt in enumerate(gt_boxes):
            iou = compute_2d_iou(pred, gt)
            cost_matrix[i, j] = 1.0 - iou

    # Perform Hungarian matching
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched = []
    unmatched_preds = set(range(num_preds))
    unmatched_gts = set(range(num_gts))

    for i, j in zip(row_ind, col_ind):
        iou = 1.0 - cost_matrix[i, j]
        if iou >= iou_threshold:
            matched.append((i, j, iou))
            unmatched_preds.discard(i)
            unmatched_gts.discard(j)

    return matched, list(unmatched_preds), list(unmatched_gts)


def computeiou(d, g, ap_thres_list=None):
    '''
    d: list[bbox_vertices (8x3)]
    g: list[bbox_vertices (8x3)]

    returns:
        iou: float32 (vol_intersect/(vol_d + vol_g - vol_intersect))
        aps: List of ap_thres_list
    '''
    if torch.cuda.is_available() and len(d) * len(g) < MAX_DTS_CROSS_GTS_FOR_IOU3D:
        device = torch.device("cuda:0") 
    else:
        device = torch.device("cpu")
    dd = torch.tensor(d, device=device, dtype=torch.float32)
    gg = torch.tensor(g, device=device, dtype=torch.float32)

    # dd_reordered = torch.zeros_like(dd)

    # dd_reordered[0::2] = dd[1::2]
    # dd_reordered[1::2] = dd[0::2]

    # gg_reordered = torch.zeros_like(gg)
    # gg_reordered[0::2] = gg[1::2]
    # gg_reordered[1::2] = gg[0::2]
    dd_reordered = dd
    gg_reordered = gg 
    
    from cubercnn.evaluation.omni3d_evaluation import box3d_overlap
    iou = box3d_overlap(dd_reordered.unsqueeze(0), gg_reordered.unsqueeze(0))

    aps = None
    if ap_thres_list is not None:
        aps = [1 if iou > thres else 0 for thres in ap_thres_list]
    return iou, aps


def visualize(image_path, K, dets, save_path, gts=None, nm_gts=None, ious=None):
    im = util.imread(image_path)
    im_2d = im.copy()  # for drawing 2D boxes separately
    K = np.array(K)
    meshes = []
    meshes_text = []
    meshes_gt = []
    meshes_gt_text = []
    meshes_nm_gt = []
    meshes_nm_gt_text = []
    colors = []
    if len(dets) > 0:
        for idx, det in enumerate(dets):
            dimensions = [det["dimensions"][0], det["dimensions"][1], det["dimensions"][2]]  # already in whl
            bbox3D = det["center_cam"] + dimensions
            color = [c / 255.0 for c in util.get_color(idx)]
            colors.append(color)

            box_mesh = util.mesh_cuboid(bbox3D, det["R"], color=color)
            meshes.append(box_mesh)
            
            # meshes_text.append('{}, {}'.format(det["category_name"], ious[idx]))
            text_mesh = '{}, {:.2f}'.format(det["category_name"], ious[idx].item()) if ious is not None else det["category_name"]

            meshes_text.append(text_mesh)

            # 2D bounding box (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, det["bbox2D"])
            cv2.rectangle(im_2d, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                im_2d, det["category_name"], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
            )
    
        if gts is not None:
            im_2d_gt = im.copy()
            im_gt = im.copy()
            for idx, gt in enumerate(gts):
                dimensions = [gt["dimensions"][0], gt["dimensions"][1], gt["dimensions"][2]]
                bbox3D_gt = gt["center_cam"] + dimensions
                color = colors[idx]
                box_mesh_gt = util.mesh_cuboid(bbox3D_gt, gt['R'], color=color)
                meshes_gt.append(box_mesh_gt)
                meshes_gt_text.append(f'{gt["category_name"].lower()}')

                x1, y1, x2, y2 = map(int, gt["bbox2D"])
                cv2.rectangle(im_2d_gt, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    im_2d_gt, gt["category_name"], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )

            im_drawn_rgb_gt, im_topdown_gt, _ = vis.draw_scene_view(
                im_gt, K.squeeze(), meshes_gt, text=meshes_gt_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
            )
        if nm_gts is not None and len(nm_gts):
            im_2d_nm_gt = im.copy()
            im_nm_gt = im.copy()
            for new_idx, nm_gt in enumerate(nm_gts):
                dimensions = [nm_gt["dimensions"][0], nm_gt["dimensions"][1], nm_gt["dimensions"][2]]
                bbox3D_nm_gt = nm_gt["center_cam"] + dimensions
                color = [c / 255.0 for c in util.get_color(idx+new_idx)]
                box_mesh_nm_gt = util.mesh_cuboid(bbox3D_nm_gt, nm_gt['R'], color=color)
                meshes_nm_gt.append(box_mesh_nm_gt)
                meshes_nm_gt_text.append(f'{nm_gt["category_name"].lower()}')

                x1, y1, x2, y2 = map(int, nm_gt["bbox2D"])
                cv2.rectangle(im_2d_nm_gt, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    im_2d_nm_gt, gt["category_name"], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )

            im_drawn_rgb_nm_gt, im_topdown_nm_gt, _ = vis.draw_scene_view(
                im_nm_gt, K.squeeze(), meshes_nm_gt, text=meshes_nm_gt_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
            )


    if len(meshes) > 0:
        im_drawn_rgb, im_topdown, _ = vis.draw_scene_view(
            im, K.squeeze(), meshes, text=meshes_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
        )
        im_concat = np.concatenate((im_2d, im_drawn_rgb, im_topdown), axis=1)
        if gts is not None:
            im_concat_gt = np.concatenate((im_2d_gt, im_drawn_rgb_gt, im_topdown_gt), axis=1)
            im_concat = np.concatenate((im_concat, im_concat_gt), axis=0)
            save_path = save_path.replace('.png', '_gt.png')
        if nm_gts is not None and len(nm_gts):
            im_concat_nm_gt = np.concatenate((im_2d_nm_gt, im_drawn_rgb_nm_gt, im_topdown_nm_gt), axis=1)
            im_concat = np.concatenate((im_concat, im_concat_nm_gt), axis=0)
        util.imwrite(im_concat, save_path)
    else:
        util.imwrite(im, save_path)


DETANY3D_DATASET_PATHS = {
    "ARKitScenes_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/arkitscenes_output_results.json",
    "KITTI_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/kitti_output_results.json",
    "SUNRGBD_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/sunrgbd_output_results.json",
    "Objectron_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/objectron_output_results.json",
    "nuScenes_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/nuscenes_output_results.json",
    "Hypersim_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/Anno/hypersim_output_results.json",
}


DETANY3D_DATASET_PATHS_CUBE = {
    "KITTI_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/kitti_output_results.json",
    "ARKitScenes_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/arkitscenes_output_results.json",
    "SUNRGBD_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/sunrgbd_output_results.json",
    "Objectron_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/objectron_output_results.json",
    "nuScenes_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/nuscenes_output_results.json",
    "Hypersim_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/inference_indomain_cubercnn_pred_prompt/hypersim_output_results.json",
}

DETANY3D_DATASET_PATHS_CUBE_SUNRGBD = {
    "SUNRGBD_test": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/sunrgbd37_target_aware/sunrgbd_output_results.json",
}

def xywh_to_xyxy(bbox):
    x, y, w, h = bbox
    x_min = x
    y_min = y
    x_max = x + w
    y_max = y + h
    return [x_min, y_min, x_max, y_max]


def xyxy_to_xywh(bbox):
    x_min, y_min, x_max, y_max = bbox
    x = x_min
    y = y_min
    w = x_max - x_min
    h = y_max - y_min
    return [x, y, w, h]


def to_float_tensor(input):
    data_type = type(input)
    if data_type != torch.Tensor:
        input = torch.tensor(input)
    return input.float()


def get_cuboid_verts_faces(box3d=None, R=None):
    if box3d is None:
        box3d = [0, 0, 0, 1, 1, 1]

    # make sure types are correct
    box3d = to_float_tensor(box3d)
    if R is not None:
        R = to_float_tensor(R)

    squeeze = len(box3d.shape) == 1
    if squeeze:
        box3d = box3d.unsqueeze(0)
        if R is not None:
            R = R.unsqueeze(0)

    n = len(box3d)
    x3d = box3d[:, 0].unsqueeze(1)
    y3d = box3d[:, 1].unsqueeze(1)
    z3d = box3d[:, 2].unsqueeze(1)
    w3d = box3d[:, 3].unsqueeze(1)
    h3d = box3d[:, 4].unsqueeze(1)
    l3d = box3d[:, 5].unsqueeze(1)
    verts = to_float_tensor(torch.zeros([n, 3, 8], device=box3d.device))

    # setup X
    verts[:, 0, [0, 3, 4, 7]] = -l3d / 2
    verts[:, 0, [1, 2, 5, 6]] = l3d / 2

    # setup Y
    verts[:, 1, [0, 1, 4, 5]] = -h3d / 2
    verts[:, 1, [2, 3, 6, 7]] = h3d / 2

    # setup Z
    verts[:, 2, [0, 1, 2, 3]] = -w3d / 2
    verts[:, 2, [4, 5, 6, 7]] = w3d / 2

    if R is not None:
        # rotate
        verts = R @ verts

    # translate
    verts[:, 0, :] += x3d
    verts[:, 1, :] += y3d
    verts[:, 2, :] += z3d

    verts = verts.transpose(1, 2)
    faces = (
        torch.tensor(
            [
                [0, 1, 2],  # front TR
                [2, 3, 0],  # front BL
                [1, 5, 6],  # right TR
                [6, 2, 1],  # right BL
                [4, 0, 3],  # left TR
                [3, 7, 4],  # left BL
                [5, 4, 7],  # back TR
                [7, 6, 5],  # back BL
                [4, 5, 1],  # top TR
                [1, 0, 4],  # top BL
                [3, 2, 6],  # bottom TR
                [6, 7, 3],  # bottom BL
            ]
        )
        .float()
        .unsqueeze(0)
        .repeat([n, 1, 1])
    )
    if squeeze:
        verts = verts.squeeze()
        faces = faces.squeeze()
    return verts, faces.to(verts.device)


def is_ignore(anno, filter_settings, image_height):

    ignore = anno["behind_camera"]
    ignore |= not bool(anno["valid3D"])

    if ignore:
        return ignore, None

    ignore |= anno["dimensions"][0] <= 0
    ignore |= anno["dimensions"][1] <= 0
    ignore |= anno["dimensions"][2] <= 0
    ignore |= anno["center_cam"][2] > filter_settings["max_depth"]
    ignore |= anno["lidar_pts"] == 0
    ignore |= anno["segmentation_pts"] == 0
    ignore |= anno["depth_error"] > 0.5

    # tightly annotated 2D boxes are not always available.
    if filter_settings["modal_2D_boxes"] and "bbox2D_tight" in anno and anno["bbox2D_tight"][0] != -1:
        bbox2D = BoxMode.convert(anno["bbox2D_tight"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    # truncated projected 2D boxes are also not always available.
    elif (
        filter_settings["trunc_2D_boxes"]
        and "bbox2D_trunc" in anno
        and not np.all([val == -1 for val in anno["bbox2D_trunc"]])
    ):
        bbox2D = BoxMode.convert(anno["bbox2D_trunc"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    # use the projected 3D --> 2D box, which requires a visible 3D cuboid.
    elif "bbox2D_proj" in anno:
        bbox2D = BoxMode.convert(anno["bbox2D_proj"], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)

    else:
        bbox2D = anno["bbox"]

    ignore |= bbox2D[3] <= filter_settings["min_height_thres"] * image_height
    ignore |= bbox2D[3] >= filter_settings["max_height_thres"] * image_height

    ignore |= anno["truncation"] >= 0 and anno["truncation"] >= filter_settings["truncation_thres"]
    ignore |= anno["visibility"] >= 0 and anno["visibility"] <= filter_settings["visibility_thres"]

    return ignore, bbox2D


def generate_data_dict(omni3d_dataset_path, dataset, oracle_2d="gdino", mode="novel", group_by_category=False):
    filter_settings = {
        "visibility_thres": 0.33333333,
        "truncation_thres": 0.33333333,
        "min_height_thres": 0.0625,
        "max_depth": 1e8,
        "category_names": None,  # will be set using eval_categories
        "ignore_names": ["dontcare", "ignore", "void"],
        "trunc_2D_boxes": True,
        "modal_2D_boxes": False,
        "max_height_thres": 1.5,
    }

    data_dict = defaultdict(list)
    total_regions = 0
    total_images = 0

    # hard coded for sunrgbd37_target_aware
    """
    if mode == "all" and dataset == "SUNRGBD" and oracle_2d == "gdino":
        dataset_name = "SUNRGBD_test"
        pth_dict = "/home/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/sunrgbd37_target_aware/sunrgbd_output_results.json"
        trgt_classes = SUN_CLASSES

        with open(os.path.join(omni3d_dataset_path, "Omni3D", f"{dataset_name}.json")) as file:
            gt_anns = json.load(file)
        imgid2info = {img["id"]: img for img in gt_anns["images"]}

        # cat_set = set()
        with open(os.path.join(omni3d_dataset_path, DETANY3D_DATASET_PATHS_CUBE_SUNRGBD[dataset_name])) as f:
            dataset = json.load(f)
        # no need to filter by category because detany3d already filtered by category
        cache_id = 0
        for instance in dataset:
            instance["cache_id"] = cache_id
            instance["bbox2D"] = xywh_to_xyxy(instance["bbox"])
            instance["image_path"] = os.path.join(omni3d_dataset_path, imgid2info[instance["image_id"]]["file_path"])
            instance["K"] = imgid2info[instance["image_id"]]["K"]
            instance["dataset_name"] = dataset_name
            data_dict[f"{oracle_2d}-{dataset_name}"].append(instance)
            total_regions += 1
            cache_id += 1
        print(f"Total regions: {total_regions}")
    """

    if dataset == "COCO":
        breakpoint()
        # grep all images in "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/coco_examples"
        image_ids = [os.path.basename(image_path).split(".")[0] for image_path in glob.glob("/home/anchiehc/project/SpatialAgents/RVILA/demo_images/coco_examples/*.jpg")]

        # sample max 20 from it
        import random
        import PIL
        image_ids = random.sample(image_ids, min(20, len(image_ids)))
        print(f"Sampled {len(image_ids)} image ids")
        for image_id in image_ids:
            image_path = os.path.join("/home/anchiehc/project/SpatialAgents/RVILA/demo_images/coco_examples", f"{image_id}.jpg")
            # read image
            pil_image = PIL.Image.open(image_path)
            w, h = pil_image.width, pil_image.height

            focal_length_ndc = 4.0
            focal_length = focal_length_ndc * h / 2
            px, py = w / 2, h / 2

            K = np.array([
                [focal_length, 0.0, px], 
                [0.0, focal_length, py], 
                [0.0, 0.0, 1.0]
            ])
            grouped_data_dict = defaultdict(list)
            grouped_data_dict[f"{oracle_2d}-COCO"].append(
                {
                    "image_id": image_id,
                    "category_name": "all objects",
                    "category_id": 0,
                    "image_path": image_path,
                    "K": K.tolist(),
                    "width": w,
                    "height": h,
                    "dataset_name": "COCO",
                    "instances": [],
                    "cache_id": image_id,
                }
            )
        return grouped_data_dict

    if mode == "novel":
        pth_dict = NOVEL_DATASET_PATHS
        trgt_classes = NOVEL_CLASSES
    elif mode == "base":
        pth_dict = BASE_DATASET_PATHS
        trgt_classes = BASE_CLASSES
    else: # all
        pth_dict = ALL_DATASET_PATHS
        trgt_classes = CATEGORY_META["thing_classes"]

    for dataset_name, dataset_pth in pth_dict.items():
        dataset_source = dataset_name.split("_")[0]
        if dataset_source != dataset:
            continue

        use_ovmono3d = True
        if oracle_2d == "gt":
            with open(os.path.join(omni3d_dataset_path, "Omni3D", f"{dataset_name}.json")) as file:
                gt_anns = json.load(file)
            imgid2info = {img["id"]: img for img in gt_anns["images"]}

            data_dict_by_image_id_and_category = defaultdict(list)

            if use_ovmono3d:
                cat_set = set()
                cache_id = 0
                for ann in tqdm(gt_anns["annotations"], total=len(gt_anns["annotations"])):
                    cat_set.add(ann["category_name"])
                    if ann["category_name"] in trgt_classes:
                        ignore, bbox = is_ignore(ann, filter_settings, imgid2info[ann["image_id"]]["height"])
                        if ignore:
                            continue
                        instance = {}
                        instance["bbox2D"] = xywh_to_xyxy(bbox)
                        instance["bbox"] = bbox

                        instance["image_id"] = ann["image_id"]
                        instance["category_id"] = CATEGORY_META["thing_dataset_id_to_contiguous_id"][
                            str(ann["category_id"])
                        ]
                        instance["bbox3D_cam"] = ann["bbox3D_cam"]
                        instance["category_name"] = ann["category_name"]
                        instance["image_path"] = os.path.join(omni3d_dataset_path, imgid2info[ann["image_id"]]["file_path"])
                        instance["K"] = imgid2info[ann["image_id"]]["K"]
                        instance["width"] = imgid2info[ann["image_id"]]["width"]
                        instance["height"] = imgid2info[ann["image_id"]]["height"]
                        instance["dataset_name"] = dataset_name
                        instance["score"] = 1.0
                        instance["cache_id"] = cache_id
                        data_dict[f"{oracle_2d}-{dataset_name}"].append(instance)
                        total_regions += 1
                        cache_id += 1

                        if group_by_category:
                            data_dict_by_image_id_and_category[f"{dataset_source}_{ann['image_id']}-{ann['category_name']}"].append(instance)

            else:
                # cat_set = set()
                with open(os.path.join(omni3d_dataset_path, DETANY3D_DATASET_PATHS[dataset_name])) as f:
                    dataset = json.load(f)
                # no need to filter by category because detany3d already filtered by category
                cache_id = 0
                for instance in dataset:
                    instance["cache_id"] = cache_id
                    instance["bbox2D"] = xywh_to_xyxy(instance["bbox"])
                    instance["image_path"] = os.path.join(omni3d_dataset_path, imgid2info[instance["image_id"]]["file_path"])
                    instance["K"] = imgid2info[instance["image_id"]]["K"]
                    instance["dataset_name"] = dataset_name
                    instance["score"] = 1.0
                    data_dict[f"{oracle_2d}-{dataset_name}"].append(instance)
                    total_regions += 1
                    cache_id += 1

            print(f"Total regions: {total_regions}")
            # print(f"Category set: {cat_set}")

        elif oracle_2d == "cube":
            with open(os.path.join(omni3d_dataset_path, "Omni3D", f"{dataset_name}.json")) as file:
                gt_anns = json.load(file)
            imgid2info = {img["id"]: img for img in gt_anns["images"]}

            with open(os.path.join(omni3d_dataset_path, DETANY3D_DATASET_PATHS_CUBE[dataset_name])) as f:
                dataset = json.load(f)
            # no need to filter by category because detany3d already filtered by category
            cache_id = 0
            for instance in dataset:
                instance["cache_id"] = cache_id
                instance["bbox2D"] = xywh_to_xyxy(instance["bbox"])
                instance["image_path"] = os.path.join(omni3d_dataset_path, imgid2info[instance["image_id"]]["file_path"])
                instance["K"] = imgid2info[instance["image_id"]]["K"]
                instance["dataset_name"] = dataset_name
                # instance["score"] = 1.0
                data_dict[f"{oracle_2d}-{dataset_name}"].append(instance)
                total_regions += 1
                cache_id += 1

        elif oracle_2d == "gdino":
            with open(os.path.join(omni3d_dataset_path, dataset_pth)) as f:
                dataset = json.load(f)
            with open(os.path.join(omni3d_dataset_path, "Omni3D", f"{dataset_name}.json")) as file:
                gt_anns = json.load(file)
            imgid2path = {img["id"]: img["file_path"] for img in gt_anns["images"]}

            print(f"Loading {len(dataset)} images from {dataset_name}")
            for img in tqdm(dataset, total=len(dataset)):
                im_path = os.path.join(omni3d_dataset_path, imgid2path[img["image_id"]])
                instances = img["instances"]

                # Filter out low-score instances if too many
                if len(instances) > 10:
                    filtered = [ins for ins in instances if ins["score"] >= 0.3]
                    if not filtered:
                        filtered = sorted(instances, key=lambda x: x["score"], reverse=True)[:10]
                else:
                    filtered = instances

                for ins in filtered:
                    ins["bbox2D"] = xywh_to_xyxy(ins["bbox"])
                    ins["image_path"] = im_path
                    ins["image_id"] = img["image_id"]
                    ins["K"] = img["K"]
                    ins["width"] = img["width"]
                    ins["height"] = img["height"]
                    ins["dataset_name"] = dataset_name
                    data_dict[f"{oracle_2d}-{dataset_name}"].append(ins)

                if not filtered:
                    print(f"No valid instances found for dataset {dataset_name}, image {img['image_id']}")

                total_images += 1
                total_regions += len(filtered)
            print(f"Total images: {total_images}")
            print(f"Total regions: {total_regions}")

        if group_by_category:
            # sort the data_dict_by_image_id_and_category by keys
            data_dict_by_image_id_and_category = dict(sorted(data_dict_by_image_id_and_category.items()))

            # turn the data_dict_by_image_id_and_category into a list of dictionaries
            cache_id = 0
            grouped_data_dict = defaultdict(list)
            for image_id_and_category, instances in data_dict_by_image_id_and_category.items():
                grouped_data_dict[f"{oracle_2d}-{dataset_name}"].append(
                    {
                        "image_id": instances[0]["image_id"],
                        "category_name": instances[0]["category_name"],
                        "category_id": instances[0]["category_id"],
                        "image_path": instances[0]["image_path"],
                        "K": instances[0]["K"],
                        "width": instances[0]["width"],
                        "height": instances[0]["height"],
                        "dataset_name": instances[0]["dataset_name"],
                        "instances": instances,
                        "cache_id": cache_id,
                    }
                )
                cache_id += 1
            data_dict = grouped_data_dict

    return data_dict
