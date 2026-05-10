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

from typing import Literal, Optional

from pydantic import BaseModel, Field
from transformers import PretrainedConfig


class LlavaConfig(PretrainedConfig):
    model_type = "llava"

    def __init__(
        self,
        llm_cfg=None,
        vision_tower_cfg=None,
        speech_tower_cfg=None,
        sound_tower_cfg=None,
        mm_projector_cfg=None,
        region_extractor_cfg=None,
        vggt_decoder_cfg=None,
        depth_tower_cfg=None,
        depth_projector_cfg=None,
        points_projector_cfg=None,
        speech_mm_projector_cfg=None,
        sound_mm_projector_cfg=None,
        perception_tower_cfg=None,
        enable_depth=None,
        use_depth_tower=None,
        enable_points=None,
        add_pe=True,
        normalize_points=None,
        use_fixed_pinhole=None,
        enable_points_align=None,
        enable_perception_loss=None,
        use_perception_tower=None,
        perception_vision_select_layer=None,
        perception_vision_select_feature=None,
        architectures=None,
        resume_path=None,
        hidden_size=None,
        mm_hidden_size=None,
        image_aspect_ratio=None,
        num_video_frames=None,
        fps=None,
        mm_vision_select_layer=None,
        mm_vision_select_feature=None,
        mm_use_im_start_end=False,
        mm_use_bos_eos_tokens: bool = False,
        unified_audio_encoder: bool = None,
        xvila_mode: bool = False,
        mm_use_im_patch_token=False,
        mm_projector_lr=None,
        vision_tower_lr=None,
        vggt_decoder_lr=None,
        vision_resolution=None,
        interpolate_mode=None,
        s2=None,
        dynamic_s2=None,
        s2_scales=None,
        s2_max_split_size=None,
        s2_resize_output_to_scale_idx=0,
        min_tiles: Optional[int] = 1,
        max_tiles: Optional[int] = 12,
        video_max_tiles: Optional[int] = 1,
        ### PS3 configs ###
        ps3=False,
        look_close_mode=None,
        num_look_close=1,
        num_token_look_close=None,
        top_down_prompt_head_type="linear",
        high_res_pos_embed=False,
        ps3_dynamic_aspect_ratio=False,
        mm_low_res_token_num=None,
        mm_scale_num=None,
        ### End of PS3 configs ###
        num_time_tokens=None,
        time_token_format=None,
        image_encoder: str = '{"_target_": "llava.model.encoders.BasicImageEncoder"}',
        video_encoder: str = '{"_target_": "llava.model.encoders.BasicVideoEncoder"}',
        **kwargs,
    ):
        super().__init__()
        self.architectures = architectures
        self.llm_cfg = llm_cfg
        self.vision_tower_cfg = vision_tower_cfg
        self.speech_tower_cfg = speech_tower_cfg
        self.sound_tower_cfg = sound_tower_cfg
        self.mm_projector_cfg = mm_projector_cfg
        self.speech_mm_projector_cfg = speech_mm_projector_cfg
        self.sound_mm_projector_cfg = sound_mm_projector_cfg
        self.resume_path = resume_path

        self.hidden_size = hidden_size
        self.mm_hidden_size = mm_hidden_size
        self.image_aspect_ratio = image_aspect_ratio
        self.num_video_frames = num_video_frames
        self.fps = fps
        self.mm_vision_select_layer = mm_vision_select_layer
        self.mm_vision_select_feature = mm_vision_select_feature
        self.mm_use_im_start_end = mm_use_im_start_end
        self.mm_use_bos_eos_tokens = mm_use_bos_eos_tokens
        self.unified_audio_encoder = unified_audio_encoder
        self.xvila_mode = xvila_mode
        self.mm_use_im_patch_token = mm_use_im_patch_token
        self.mm_projector_lr = mm_projector_lr
        self.vision_tower_lr = vision_tower_lr
        self.vggt_decoder_lr = vggt_decoder_lr
        self.vision_resolution = vision_resolution
        self.interpolate_mode = interpolate_mode
        self.s2 = s2
        self.dynamic_s2 = dynamic_s2
        self.s2_scales = s2_scales
        self.s2_max_split_size = s2_max_split_size
        self.s2_resize_output_to_scale_idx = s2_resize_output_to_scale_idx
        self.min_tiles = min_tiles
        self.max_tiles = max_tiles
        self.video_max_tiles = video_max_tiles
        self.ps3 = ps3
        self.look_close_mode = look_close_mode
        self.num_look_close = num_look_close
        self.num_token_look_close = num_token_look_close
        self.top_down_prompt_head_type = top_down_prompt_head_type
        self.high_res_pos_embed = high_res_pos_embed
        self.ps3_dynamic_aspect_ratio = ps3_dynamic_aspect_ratio
        self.mm_low_res_token_num = mm_low_res_token_num
        self.mm_scale_num = mm_scale_num
        self.num_time_tokens = num_time_tokens
        self.time_token_format = time_token_format

        self.image_encoder = image_encoder
        self.video_encoder = video_encoder

        # RVILA
        self.region_extractor_cfg = region_extractor_cfg
        self.vggt_decoder_cfg = vggt_decoder_cfg
        self.depth_tower_cfg = depth_tower_cfg
        self.depth_projector_cfg = depth_projector_cfg
        self.enable_depth = enable_depth
        self.use_depth_tower = use_depth_tower
        self.enable_perception_loss = enable_perception_loss
        self.use_perception_tower = use_perception_tower
        self.perception_vision_select_layer = perception_vision_select_layer
        self.perception_vision_select_feature = perception_vision_select_feature
        self.perception_tower_cfg = perception_tower_cfg
        self.points_projector_cfg = points_projector_cfg
        self.enable_points = enable_points
        self.normalize_points = normalize_points
        self.enable_points_align = enable_points_align
        self.use_fixed_pinhole = use_fixed_pinhole
        self.add_pe = add_pe


class JsonSchemaResponseFormat(BaseModel):
    schema_: str = Field(alias="schema")


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaResponseFormat] = None
