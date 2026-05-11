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

"""Dataset-mixture registry.

This file used to ship a few hundred entries that pointed at internal
NVIDIA cluster paths. For the GR3D release that registry has been
removed; only the API surface remains so the training entry point still
imports. To wire up your own datasets, add entries inside
``register_datasets_mixtures`` (or call ``add_dataset`` from elsewhere)
following the example below.

For reference and a richer set of dataset adapters, see the open-source
VILA codebase: https://github.com/NVlabs/VILA.
"""

import warnings
from dataclasses import dataclass, field


@dataclass
class Dataset:
    dataset_name: str
    dataset_type: str = field(default="torch")
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    meta_path: str = field(default=None, metadata={"help": "Path to the meta data for webdataset."})
    image_path: str = field(default=None, metadata={"help": "Path to the training image data."})
    caption_choice: str = field(default=None, metadata={"help": "Path to the caption directory for recaption."})
    description: str = field(default=None)
    test_script: str = (None,)
    maintainer: str = (None,)
    caption_choice_2: str = field(default=None, metadata={"help": "Path to the captions for webdataset."})
    start_idx: float = field(default=-1, metadata={"help": "Start index of the dataset."})
    end_idx: float = field(default=-1, metadata={"help": "Start index of the dataset."})


DATASETS_LEGACY = {}


def add_dataset(dataset):
    if dataset.dataset_name in DATASETS_LEGACY:
        warnings.warn(f"{dataset.dataset_name} already existed in DATASETS. Make sure the name is unique.")
    assert "+" not in dataset.dataset_name, "Dataset name cannot include symbol '+'."
    DATASETS_LEGACY.update({dataset.dataset_name: dataset})


def register_datasets_mixtures():
    """Populate DATASETS_LEGACY here. Stubbed in the GR3D release — see the
    module docstring. Example::

        my_dataset = Dataset(
            dataset_name="my_dataset",
            dataset_type="torch",
            data_path="/path/to/annotations.json",
            image_path="/path/to/images",
        )
        add_dataset(my_dataset)
    """
    pass
