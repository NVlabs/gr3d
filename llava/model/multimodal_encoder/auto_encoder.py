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

import torch
from transformers import AutoImageProcessor, AutoModel, PretrainedConfig

from llava.model.multimodal_encoder.vision_encoder import VisionTower


class AutoVisionTower(VisionTower):
    def __init__(self, model_name_or_path: str, config: PretrainedConfig) -> None:
        super().__init__(model_name_or_path, config)

        self.vision_tower = AutoModel.from_pretrained(
            model_name_or_path,
            attn_implementation=config._attn_implementation,
            torch_dtype=eval(config.model_dtype),
        )
        self.image_processor = AutoImageProcessor.from_pretrained(model_name_or_path)
        self.is_loaded = True
        
        self.select_layer = getattr(config, "perception_vision_select_layer", -2)
        self.select_feature = getattr(config, "perception_vision_select_feature", "patch")
        print(f"Overwriting select_layer and select_feature into {self.select_layer} and {self.select_feature}")