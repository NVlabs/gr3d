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

"""Loader for scripts/v1_5/eval/omni3d.yaml.

Resolves ${VAR:default} placeholders against the process environment and
returns a dataclass holding the absolute paths needed by both stages of the
cotdet3d / ovmono3d evaluation pipeline.
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional

import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_DEFAULT_CONFIG = os.path.join(_REPO_ROOT, "scripts", "v1_5", "eval", "omni3d.yaml")

_ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::([^}]*))?\}")


def _expand(value: str) -> str:
    def repl(m: re.Match) -> str:
        var, default = m.group(1), m.group(2) or ""
        return os.environ.get(var, default)

    return _ENV_PATTERN.sub(repl, value)


@dataclass
class Omni3DConfig:
    omni3d_root: str
    image_root: str
    splits: Dict[str, str]  # dataset_name -> JSON path relative to omni3d_root

    def json_path(self, dataset_name: str) -> str:
        rel = self.splits[dataset_name]
        return rel if os.path.isabs(rel) else os.path.join(self.omni3d_root, rel)


def load_omni3d_config(
    config_path: Optional[str] = None,
    omni3d_root_override: Optional[str] = None,
) -> Omni3DConfig:
    path = config_path or _DEFAULT_CONFIG
    with open(path) as f:
        raw = yaml.safe_load(f)

    omni3d_root = omni3d_root_override or _expand(raw["omni3d_root"])
    image_root = omni3d_root_override or _expand(raw["image_root"])

    return Omni3DConfig(
        omni3d_root=os.path.abspath(omni3d_root),
        image_root=os.path.abspath(image_root),
        splits=dict(raw["splits"]),
    )
