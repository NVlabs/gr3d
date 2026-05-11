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

"""Stage 2 of cotdet3d evaluation: score the .pth predictions written by
model_cotdet3d.py using cubercnn's Omni3DEvaluationHelper.

Expects per-dataset prediction files named ``<oracle_2d>-<dataset_name>.pth``
inside ``--input-path``. ``--mode`` selects which dataset_names are eligible
(base / novel / all) and which categories are scored.
"""

import argparse
import logging
import os

import torch
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger

from llava.eval.ovmono3d_utils import _bootstrap  # noqa: F401  (sets sys.path for cubercnn)
from llava.eval.ovmono3d_utils.config import load_omni3d_config
from llava.eval.ovmono3d_utils.eval_utils import (
    BASE_CLASSES,
    CATEGORY_META,
    NOVEL_CLASSES,
    TEST_ALL,
    TEST_BASE,
    TEST_NOVEL,
    get_omni3d_categories,
)

from cubercnn import util
from cubercnn.data.datasets import load_omni3d_json
from cubercnn.evaluation import Omni3DEvaluationHelper

logger = logging.getLogger("cubercnn")

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CATEGORY_META_PATH = os.path.join(_REPO_ROOT, "configs", "category_meta.json")

# Filter thresholds shared with the Omni3D / Cube R-CNN evaluator. Identical
# to what vlmevalkit's Omni3D evaluator uses; do not change without intent.
_FILTER_SETTINGS = {
    "visibility_thres": 0.33333333,
    "truncation_thres": 0.33333333,
    "min_height_thres": 0.0625,
    "max_depth": 1e8,
    "category_names": None,  # set per-mode below
    "ignore_names": ["dontcare", "ignore", "void"],
    "trunc_2D_boxes": True,
    "modal_2D_boxes": False,
    "max_height_thres": 1.5,
}


def _discover_predictions(input_path: str, mode: str, oracle_2d: str):
    """Return the dataset_names (e.g. KITTI_test) found in <input_path> that
    match the requested mode and oracle_2d filename prefix."""
    candidates = sorted(
        f for f in os.listdir(input_path)
        if f.endswith(".pth") and f.startswith(f"{oracle_2d}-")
    )
    eligible = {"base": TEST_BASE, "novel": TEST_NOVEL, "all": TEST_ALL}[mode]

    dataset_names = set()
    for f in candidates:
        # Filename is "<oracle_2d>-<dataset_name>.pth"
        dataset_name = f[len(oracle_2d) + 1 : -len(".pth")]
        if dataset_name in eligible:
            dataset_names.add(dataset_name)
    return dataset_names


def eval_ovmono3d(input_path, mode, oracle_2d, omni3d_root=None):
    output_folder = os.path.join(input_path, "evaluation")
    setup_logger(output=output_folder, distributed_rank=0, name="cubercnn")

    cfg = load_omni3d_config(omni3d_root_override=omni3d_root)

    dataset_names = _discover_predictions(input_path, mode, oracle_2d)
    print(f"Found dataset names: {dataset_names}")
    if not dataset_names:
        raise ValueError(f"No {oracle_2d}-*.pth result files found in {input_path}")

    filter_settings = dict(_FILTER_SETTINGS)
    if mode == "novel":
        filter_settings["category_names"] = dataset_names
        eval_categories = NOVEL_CLASSES
    elif mode == "base":
        filter_settings["category_names"] = dataset_names
        eval_categories = BASE_CLASSES
    else:  # all
        filter_settings["category_names"] = CATEGORY_META["thing_classes"]
        eval_categories = set()
        for dataset_name in dataset_names:
            eval_categories.update(get_omni3d_categories(dataset_name))

    for dataset_name in dataset_names:
        path_to_json = cfg.json_path(dataset_name)
        path_to_image_root = cfg.image_root
        logger.info(
            f"Registering {dataset_name}: json={path_to_json} images={path_to_image_root}"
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

    # cubercnn's Omni3DEvaluationHelper looks up class names via the global
    # "omni3d_model" metadata catalog entry.
    metadata = util.load_json(_CATEGORY_META_PATH)
    MetadataCatalog.get("omni3d_model").thing_classes = metadata["thing_classes"]
    MetadataCatalog.get("omni3d_model").thing_dataset_id_to_contiguous_id = {
        int(k): v for k, v in metadata["thing_dataset_id_to_contiguous_id"].items()
    }

    eval_helper = Omni3DEvaluationHelper(
        list(dataset_names),
        filter_settings,
        output_folder,
        iter_label="final",
        only_2d=False,
        eval_categories=eval_categories,
    )

    for dataset_name in dataset_names:
        logger.info(f"Evaluating predictions for {dataset_name}")
        DatasetCatalog.get(dataset_name)
        pred_path = os.path.join(input_path, f"{oracle_2d}-{dataset_name}.pth")
        with PathManager.open(pred_path, "rb") as f:
            predictions = torch.load(f)
        # Uniform score: we don't rank predictions by confidence in this pipeline,
        # so AP@k is computed against a single recall point.
        for pred in predictions:
            for instance in pred["instances"]:
                instance["score"] = 1
        print(f"Predictions: {len(predictions)}")
        eval_helper.add_predictions(dataset_name, predictions)
        eval_helper.evaluate(dataset_name)
        eval_helper.save_predictions(dataset_name)
    eval_helper.summarize_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True,
                        help="Directory containing <oracle_2d>-<dataset>.pth prediction files.")
    parser.add_argument("--mode", default="all", choices=["base", "novel", "all"])
    parser.add_argument("--oracle-2d", default="gt", choices=["gt"])
    parser.add_argument(
        "--omni3d-root",
        default=None,
        help="Override Omni3D data root. Falls back to OMNI3D_DATA_ROOT env var or scripts/v1_5/eval/omni3d.yaml.",
    )
    args = parser.parse_args()

    eval_ovmono3d(args.input_path, args.mode, args.oracle_2d, omni3d_root=args.omni3d_root)
