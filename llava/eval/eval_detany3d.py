import argparse
import json
import logging
import os
import sys

import torch
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger

from llava.eval.ovmono3d_utils.eval_utils import BASE_CLASSES, NOVEL_CLASSES, TEST_BASE, TEST_NOVEL, SUN_CLASSES

sys.path.append("/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/ovmono3d")
from cubercnn.data.datasets import load_omni3d_json
from cubercnn.evaluation import Omni3DEvaluationHelper

logger = logging.getLogger("cubercnn")

# monkey patch the cubercnn util.load_json to load the category_meta.json from the correct path
from cubercnn import util

original_load_json = util.load_json


def patched_load_json(path):
    if path == "configs/category_meta.json":
        path = "llava/eval/ovmono3d_utils/category_meta.json"
    return original_load_json(path)


util.load_json = patched_load_json


def eval_ovmono3d(input_path, mode, oracle_2d):
    # set output folder
    output_folder = os.path.join(input_path, "evaluation")
    setup_logger(output=output_folder, distributed_rank=0, name="cubercnn")

    # search the input_path for output files
    input_files = [f for f in os.listdir(input_path) if f.endswith(".json")]
    input_files.sort()

    # filter based on mode
    if mode == "novel":
        input_files = [f for f in input_files if "novel" in f]
    elif mode == "base":
        input_files = [
            f for f in input_files if ("ark" in f or "kitti" in f or "sun" in f or "objectron" in f or "nuscenes" in f or "hypersim" in f)
        ]
    else:
        input_files = [
            f for f in input_files if ("sun" in f )
        ]


    # parse the filenames to get the dataset names f"{output_dir}/{args.oracle_2d}-{dataset}.pth")
    dataset_names = set()
    files_dict = {}
    for f in input_files:
        dataset_short = f"{f.split('_')[0]}"
        if dataset_short == "arkitscenes":
            dataset_name = "ARKitScenes_test"
        elif dataset_short == "kitti":
            dataset_name = "KITTI_test"
        elif dataset_short == "sunrgbd":
            dataset_name = "SUNRGBD_test"
        elif dataset_short == "objectron":
            dataset_name = "Objectron_test"
        elif dataset_short == "nuscenes":
            dataset_name = "nuScenes_test"
        elif dataset_short == "hypersim":
            dataset_name = "Hypersim_test"
        else:
            raise ValueError(f"Unknown dataset: {dataset_short}")
        files_dict[dataset_name] = f
        dataset_names.add(dataset_name)
    print(f"Found Dataset names: {dataset_names}")

    if len(dataset_names) == 0:
        raise ValueError(f"No result files found in {input_path}")

    # filter settings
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

    if mode == "novel":
        assert dataset_names.issubset(TEST_NOVEL)
        filter_settings["category_names"] = dataset_names_test = dataset_names
        eval_categories = NOVEL_CLASSES
    elif mode == "base":
        assert dataset_names.issubset(TEST_BASE)
        filter_settings["category_names"] = dataset_names_test = dataset_names
        eval_categories = BASE_CLASSES
    else: # all
        assert dataset_names.issubset(TEST_BASE)
        dataset_names_test = dataset_names
        filter_settings["category_names"] = None
        eval_categories = SUN_CLASSES

    for dataset_name in dataset_names_test:
        # register the dataset
        logger.info(f"Registering dataset {dataset_name}")
        path_to_json = os.path.join(
            "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/ovmono3d/datasets/Omni3D",
            dataset_name + ".json",
        )
        path_to_image_root = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/ovmono3d/datasets"
        print(
            f"Registering dataset {dataset_name}, path_to_json: {path_to_json}, path_to_image_root: {path_to_image_root}"
        )
        DatasetCatalog.register(
            dataset_name,
            lambda p=path_to_json, r=path_to_image_root, d=dataset_name: load_omni3d_json(
                p, r, d, filter_settings, filter_empty=False
            ),
        )
        MetadataCatalog.get(dataset_name).set(
            json_file=path_to_json, image_root=path_to_image_root, evaluator_type="coco"
        )

    # register the categories
    metadata = util.load_json("llava/eval/ovmono3d_utils/category_meta.json")
    thing_classes = metadata["thing_classes"]
    id_map = {int(key): val for key, val in metadata["thing_dataset_id_to_contiguous_id"].items()}
    MetadataCatalog.get("omni3d_model").thing_classes = thing_classes
    MetadataCatalog.get("omni3d_model").thing_dataset_id_to_contiguous_id = id_map

    eval_helper = Omni3DEvaluationHelper(
        list(dataset_names_test),
        filter_settings,
        output_folder,
        iter_label="final",
        only_2d=False,
        eval_categories=eval_categories,
    )

    for dataset_name in dataset_names_test:
        logger.info(f"Evaluating predictions for {dataset_name}")
        DatasetCatalog.get(dataset_name)
        pred_path = os.path.join(input_path, files_dict[dataset_name])
        with PathManager.open(pred_path, "rb") as f:
            predictions = json.load(f)
        print(f"Predictions: {len(predictions)}")
        eval_helper.add_predictions(dataset_name, predictions)
        eval_helper.evaluate(dataset_name)
        eval_helper.save_predictions(dataset_name)
    eval_helper.summarize_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/DetAny3D/exps/inference/sunrgbd37_target_aware/", help="prediction path")
    parser.add_argument("--mode", default="base", choices=["base", "novel", "all"])
    parser.add_argument("--oracle-2d", default="gt", choices=["gt", "gdino"])
    args = parser.parse_args()

    eval_ovmono3d(args.input_path, args.mode, args.oracle_2d)