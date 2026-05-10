#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import copy
import json
import logging
import os
import os.path as osp
from pickle import FALSE
import warnings
from abc import ABC
from collections import OrderedDict, defaultdict, deque
from copy import deepcopy
from itertools import chain
from math import ceil, floor
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import PIL
import re
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from hydra.utils import instantiate
from transformers import AutoConfig, GenerationConfig, LogitsProcessor, PreTrainedModel
from transformers.modeling_utils import ContextManagers, no_init_weights

from llava.constants import DEFAULT_DEPTH_TOKEN, DEFAULT_IMAGE_TOKEN, IGNORE_INDEX, NUM_EXTRA_TOKENS_VILA, NUM_EXTRA_TOKENS_XVILA
from llava.mm_utils import process_image, process_images, dynamic_process_masks, process_masks, normalize_list_of_coords, check_and_resize_pointmaps, dynamic_process_xyzs, process_xyzs, process_depth, dynamic_process_xyzs
from llava.model.configuration_llava import LlavaConfig, ResponseFormat
from llava.model.language_model.builder import build_llm_and_tokenizer
from llava.model.multimodal_encoder.builder import build_vision_tower
from llava.model.multimodal_projector.builder import build_mm_projector
from llava.model.region_extractor.builder import build_region_extractor
from llava.model.vggt_decoder.builder import build_vggt_decoder
from llava.model.points_projector.builder import build_points_projector
from llava.model.utils import get_model_config
from llava.train.sequence_parallel import get_pg_manager
from llava.utils import distributed
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.media import Mask
from llava.utils.media import Video


class LlavaMetaModel(ABC):
    def _init_llm(self, llm_cfg, config, *args, **kwargs):
        llm, tokenizer = build_llm_and_tokenizer(llm_cfg, config, *args, **kwargs)
        return llm, tokenizer

    def init_vlm(self, config: PreTrainedModel = None, *args, **kwargs):
        # TODO(ligeng): figure out how from_config and from_pretrained works in HF implementation.
        if (
            hasattr(self, "llm")
            or hasattr(self, "vision_tower")
            or hasattr(self, "mm_projector")
            or hasattr(self, "region_extractor")
            or hasattr(self, "vggt_decoder")
        ):
            # already initialized, skipped
            return

        model_dtype = getattr(config, "model_dtype", "torch.float16")
        if not hasattr(config, "model_dtype"):
            warnings.warn("model_dtype not found in config, defaulting to torch.float16.")
            config.model_dtype = model_dtype

        cfgs = get_model_config(config)
        print(cfgs)
        if len(cfgs) == 3:
            llm_cfg, vision_tower_cfg, mm_projector_cfg = cfgs
        elif len(cfgs) == 4:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg = cfgs
        elif len(cfgs) == 5:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, vggt_decoder_cfg = cfgs
        elif len(cfgs) == 6:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, depth_tower_cfg, depth_projector_cfg = cfgs
        elif len(cfgs) == 7:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, vggt_decoder_cfg, depth_tower_cfg, depth_projector_cfg = cfgs
        elif len(cfgs) == 8:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, vggt_decoder_cfg, depth_tower_cfg, depth_projector_cfg, points_projector_cfg = cfgs
        else:
            raise ValueError(
                "`llm_cfg` `mm_projector_cfg` `vision_tower_cfg` `region_extractor_cfg` `vggt_decoder_cfg` `depth_tower_cfg` `depth_projector_cfg` `points_projector_cfg` not found in the config."
            )

        self.llm, self.tokenizer = self._init_llm(llm_cfg, config, *args, **kwargs)
        self.vision_tower = build_vision_tower(vision_tower_cfg, config)
        self.mm_projector = build_mm_projector(mm_projector_cfg, config)
        self.region_extractor = build_region_extractor(region_extractor_cfg, config)
        self.vggt_decoder = build_vggt_decoder(vggt_decoder_cfg, config)
        self.points_projector = build_points_projector(points_projector_cfg, config)

        if hasattr(config, "enable_perception_loss"):
            if config.enable_perception_loss:
                # print(f"Building perception tower {config.perception_tower}")
                # /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA/runs/pretrain/dinov2-large
                self.perception_tower = build_vision_tower("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA/runs/pretrain/dinov2-large", config)
            else:
                self.perception_tower = None

        if hasattr(config, "enable_depth") and config.enable_depth:
            self.depth_projector = build_mm_projector(depth_projector_cfg, config)
        else:
            self.depth_projector = None
        if hasattr(config, "use_depth_tower") and config.use_depth_tower:
            self.depth_tower = build_vision_tower(depth_tower_cfg, config)
        else:
            self.depth_tower = None

        print("self.perception_tower: ", self.perception_tower)

        if hasattr(config, "tune_depth_tower") and config.tune_depth_tower:
            assert hasattr(config, "use_depth_tower") and config.use_depth_tower, "tune_depth_tower must be set if use_depth_tower is True"

        # NOTE(ligeng): for xgrammer init, <image> <vila/video> and <vila/sentinel>
        if config.xvila_mode:
            NUM_EXTRA_TOKENS = NUM_EXTRA_TOKENS_VILA + NUM_EXTRA_TOKENS_XVILA
            logging.info(f"Init VLM in xvila mode, extra tokens: {NUM_EXTRA_TOKENS_VILA} + {NUM_EXTRA_TOKENS_XVILA}")
        else:
            NUM_EXTRA_TOKENS = NUM_EXTRA_TOKENS_VILA

        if isinstance(self.config, dict):
            self.vocab_size = config.llm_cfg["vocab_size"] + NUM_EXTRA_TOKENS
        else:
            self.vocab_size = self.tokenizer.vocab_size + NUM_EXTRA_TOKENS
            logging.info(
                f"[XGrammar] config is not a dict, loading vocab size from tokenizer {self.tokenizer.vocab_size} + {NUM_EXTRA_TOKENS} => {self.vocab_size}"
            )

        # XGrammar tokenizer and grammar compiler
        # lazy init only when specified json output during inference
        self.grammar_compiler = None

        self.encoders = {}
        for name in ["image", "video"]:
            config = getattr(self.config, f"{name}_encoder")
            if isinstance(config, str):
                config = json.loads(config)
            self.encoders[name] = instantiate(config, parent=self)
            

        self.post_config()
        self.is_loaded = True

        assert (
            self.llm is not None
            or self.vision_tower is not None
            or self.mm_projector is not None
            or self.region_extractor is not None
            or self.vggt_decoder is not None
        ), "At least one of the components must be instantiated."

    @classmethod
    def load_from_config(cls, model_path_or_config, *args, **kwargs):
        pass

    ## FIXME we will use this function to load model in the future
    @classmethod
    def load_pretrained(cls, model_path_or_config, *args, **kwargs):
        kwargs.pop("config", None)

        if isinstance(model_path_or_config, str):
            config = AutoConfig.from_pretrained(model_path_or_config)
        elif isinstance(model_path_or_config, LlavaConfig):
            config = model_path_or_config
        else:
            raise NotImplementedError(
                f"wrong type, {type(model_path_or_config)} \
                                      {isinstance(model_path_or_config, LlavaConfig)}"
            )

        model_dtype = getattr(config, "model_dtype", "torch.float16")
        if not hasattr(config, "model_dtype"):
            warnings.warn("model_dtype not found in config, defaulting to torch.float16.")
            config.model_dtype = model_dtype

        cfgs = get_model_config(config)
        if len(cfgs) == 3:
            llm_cfg, vision_tower_cfg, mm_projector_cfg = cfgs
        elif len(cfgs) == 4:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg = cfgs
        elif len(cfgs) == 5:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, vggt_decoder_cfg = cfgs
        elif len(cfgs) == 6:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, depth_tower_cfg, depth_projector_cfg = cfgs
        elif len(cfgs) == 8:
            llm_cfg, vision_tower_cfg, mm_projector_cfg, region_extractor_cfg, vggt_decoder_cfg, depth_tower_cfg, depth_projector_cfg, points_projector_cfg = cfgs
        else:
            raise ValueError(
                "`llm_cfg` `mm_projector_cfg` `vision_tower_cfg` `region_extractor_cfg` `vggt_decoder_cfg` `depth_tower_cfg` `depth_projector_cfg` `points_projector_cfg` not found in the config."
            )

        # print(llm_cfg, vision_tower_cfg, mm_projector_cfg); input("DEBUG load_pretrained")
        init_context = [
            no_init_weights(_enable=True),
        ]
        # print("Before Init Context")
        # if hasattr(config, "deepspeed") and "mics" in config.deepspeed:
        #     print("Using MiCS_Init")
        #     import deepspeed
        #     init_context.append(deepspeed.zero.MiCS_Init(config_dict_or_path=config.deepspeed))
        with ContextManagers(init_context):
            vlm = cls(config, *args, **kwargs)
        # print(llm_cfg, vision_tower_cfg, mm_projector_cfg); input("DEBUG load_pretrained finish")

        if (
            hasattr(vlm, "llm")
            or hasattr(vlm, "vision_tower")
            or hasattr(vlm, "mm_projector")
            or hasattr(vlm, "region_extractor")
            or hasattr(vlm, "vggt_decoder")
            or hasattr(vlm, "depth_tower")
            or hasattr(vlm, "depth_projector")
            or hasattr(vlm, "points_projector")
        ):
            if vlm.is_loaded:
                return vlm

        vlm.llm, vlm.tokenizer = build_llm_and_tokenizer(llm_cfg, config, *args, **kwargs)
        vlm.vision_tower = build_vision_tower(vision_tower_cfg, config)
        vlm.mm_projector = build_mm_projector(mm_projector_cfg, config)
        vlm.region_extractor = build_region_extractor(region_extractor_cfg, config)
        vlm.vggt_decoder = build_vggt_decoder(vggt_decoder_cfg, config)
        vlm.points_projector = build_points_projector(points_projector_cfg, config)

        if hasattr(config, "enable_depth") and config.enable_depth:
            vlm.depth_projector = build_mm_projector(depth_projector_cfg, config)
        else:
            vlm.depth_projector = None
        if hasattr(config, "use_depth_tower") and config.use_depth_tower:
            vlm.depth_tower = build_vision_tower(depth_tower_cfg, config)
        else:
            vlm.depth_tower = None

        self.post_config()
        self.is_loaded = True

        # FIXME(ligeng, yunhao): llm should never be none here.
        assert (
            vlm.llm is not None
            or vlm.vision_tower is not None
            or vlm.mm_projector is not None
            or vlm.region_extractor is not None
            or vlm.vggt_decoder is not None
            or vlm.depth_tower is not None
            or vlm.depth_projector is not None
            or vlm.points_projector is not None
        ), "At least one of the components must be instantiated."
        return vlm

    ## FIXME we will use this function to save the model in the future
    def save_pretrained(self, output_dir, state_dict=None):
        if state_dict is None:
            # other wise fetch from deepspeed
            # state_dict = accelerator.get_state_dict(is_deepspeed_enabled)
            state_dict = self.state_dict()

        if getattr(self, "tokenizer", None):
            self.tokenizer.save_pretrained(osp.join(output_dir, "llm"))

        if self.get_llm():
            print(f"saving llm to {osp.join(output_dir, 'llm')}")
            self.llm.config._name_or_path = osp.join(output_dir, "llm")
            llm_state_dict = OrderedDict({k.split("llm.")[-1]: v for k, v in state_dict.items() if "llm" in k})
            self.llm.save_pretrained(os.path.join(output_dir, "llm"), state_dict=llm_state_dict)
            self.config.llm_cfg = self.llm.config

        if self.get_vision_tower():
            print(f"saving vision_tower to {osp.join(output_dir, 'vision_tower')}")
            self.vision_tower.config._name_or_path = osp.join(output_dir, "vision_tower")
            vision_tower_state_dict = OrderedDict(
                {k.split("vision_tower.vision_tower.")[-1]: v for k, v in state_dict.items() if "vision_tower" in k and "depth_tower" not in k and "perception_tower" not in k}
            )
            self.vision_tower.vision_tower.save_pretrained(
                os.path.join(output_dir, "vision_tower"),
                state_dict=vision_tower_state_dict,
            )
            self.vision_tower.image_processor.save_pretrained(os.path.join(output_dir, "vision_tower"))
            self.config.vision_tower_cfg = self.vision_tower.config
            if hasattr(self.config.vision_tower_cfg, "auto_map"):
                if "radio" not in self.get_vision_tower().__class__.__name__.lower():
                    delattr(self.config.vision_tower_cfg, "auto_map")

        if self.get_mm_projector():
            print(f"saving mm_projector to {osp.join(output_dir, 'mm_projector')}")
            self.mm_projector.config._name_or_path = osp.join(output_dir, "mm_projector")
            mm_projector_state_dict = OrderedDict(
                {k.split("mm_projector.")[-1]: v for k, v in state_dict.items() if "mm_projector" in k}
            )
            self.mm_projector.save_pretrained(
                os.path.join(output_dir, "mm_projector"),
                state_dict=mm_projector_state_dict,
            )
            self.config.mm_projector_cfg = self.mm_projector.config

        if self.get_region_extractor():
            print(f"saving region_extractor to {osp.join(output_dir, 'region_extractor')}")
            self.region_extractor.config._name_or_path = osp.join(output_dir, "region_extractor")
            region_extractor_state_dict = OrderedDict(
                {k.split("region_extractor.")[-1]: v for k, v in state_dict.items() if "region_extractor" in k}
            )
            self.region_extractor.save_pretrained(os.path.join(output_dir, "region_extractor"), state_dict=region_extractor_state_dict)
            self.config.region_extractor_cfg = self.region_extractor.config

        if self.get_vggt_decoder():
            print(f"saving vggt_decoder to {osp.join(output_dir, 'vggt_decoder')}")
            self.vggt_decoder.config._name_or_path = osp.join(output_dir, "vggt_decoder")
            vggt_decoder_state_dict = OrderedDict(
                {k.split("vggt_decoder.")[-1]: v for k, v in state_dict.items() if "vggt_decoder" in k}
            )
            self.vggt_decoder.save_pretrained(os.path.join(output_dir, "vggt_decoder"), state_dict=vggt_decoder_state_dict)
            self.config.vggt_decoder_cfg = self.vggt_decoder.config

        if self.get_depth_tower():
            print(f"saving depth_tower to {osp.join(output_dir, 'depth_tower')}")
            self.depth_tower.config._name_or_path = osp.join(output_dir, "depth_tower")
            depth_tower_state_dict = OrderedDict(
                {k.split("depth_tower.vision_tower.")[-1]: v for k, v in state_dict.items() if "depth_tower" in k}
            )
            self.depth_tower.vision_tower.save_pretrained(
                os.path.join(output_dir, "depth_tower"),
                state_dict=depth_tower_state_dict,
            )
            self.depth_tower.image_processor.save_pretrained(os.path.join(output_dir, "depth_tower"))
            self.config.depth_tower_cfg = self.depth_tower.config
            if hasattr(self.config.depth_tower_cfg, "auto_map"):
                if "radio" not in self.get_depth_tower().__class__.__name__.lower():
                    delattr(self.config.depth_tower_cfg, "auto_map")

        if self.get_depth_projector():
            print(f"saving depth_projector to {osp.join(output_dir, 'depth_projector')}")
            self.depth_projector.config._name_or_path = osp.join(output_dir, "depth_projector")
            depth_projector_state_dict = OrderedDict(
                {k.split("depth_projector.")[-1]: v for k, v in state_dict.items() if "depth_projector" in k}
            )
            self.depth_projector.save_pretrained(
                os.path.join(output_dir, "depth_projector"),
                state_dict=depth_projector_state_dict,
            )
            self.config.depth_projector_cfg = self.depth_projector.config

        if self.get_points_projector():
            print(f"saving points_projector to {osp.join(output_dir, 'points_projector')}")
            self.points_projector.config._name_or_path = osp.join(output_dir, "points_projector")
            points_projector_state_dict = OrderedDict(
                {k.split("points_projector.")[-1]: v for k, v in state_dict.items() if "points_projector" in k}
            )
            self.points_projector.save_pretrained(os.path.join(output_dir, "points_projector"), state_dict=points_projector_state_dict)
            self.config.points_projector_cfg = self.points_projector.config

        if hasattr(self.config, "enable_depth") and self.config.enable_depth:
            self.config.enable_depth = True
        else:
            self.config.enable_depth = False

        if hasattr(self.config, "use_depth_tower") and self.config.use_depth_tower:
            self.config.use_depth_tower = True
        else:
            self.config.use_depth_tower = False

        ## update and save top-level config
        self.config._name_or_path = output_dir
        self.config.architectures = [self.__class__.__name__]
        self.config.save_pretrained(output_dir)

    def get_llm(self):
        llm = getattr(self, "llm", None)
        if type(llm) is list:
            llm = llm[0]
        return llm

    def get_lm_head(self):
        lm_head = getattr(self.get_llm(), "lm_head", None)
        return lm_head

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def get_perception_tower(self):
        perception_tower = getattr(self, "perception_tower", None)
        if type(perception_tower) is list:
            perception_tower = perception_tower[0]
        return perception_tower

    def get_mm_projector(self):
        mm_projector = getattr(self, "mm_projector", None)
        if type(mm_projector) is list:
            mm_projector = mm_projector[0]
        return mm_projector

    def get_region_extractor(self):
        region_extractor = getattr(self, "region_extractor", None)
        if type(region_extractor) is list:
            region_extractor = region_extractor[0]
        return region_extractor

    def get_vggt_decoder(self):
        vggt_decoder = getattr(self, "vggt_decoder", None)
        if type(vggt_decoder) is list:
            vggt_decoder = vggt_decoder[0]
        return vggt_decoder

    def get_depth_tower(self):
        depth_tower = getattr(self, "depth_tower", None)
        if type(depth_tower) is list:
            depth_tower = depth_tower[0]
        return depth_tower

    def get_depth_projector(self):
        depth_projector = getattr(self, "depth_projector", None)
        if type(depth_projector) is list:
            depth_projector = depth_projector[0]
        return depth_projector

    def get_points_projector(self):
        points_projector = getattr(self, "points_projector", None)
        return points_projector

    def get_top_down_prompt_head(self):
        top_down_prompt_head = getattr(self.get_mm_projector(), "top_down_prompt_head", None)
        return top_down_prompt_head

    def post_config(self):
        self.training = self.get_llm().training
        ## configuration
        if getattr(self.config, "llm_cfg", None) is None:
            self.config.llm_cfg = self.llm.config
        if getattr(self.config, "vision_tower_cfg", None) is None:
            self.config.vision_tower_cfg = self.vision_tower.config
        if getattr(self.config, "mm_projector_cfg", None) is None:
            self.config.mm_projector_cfg = self.mm_projector.config
        if getattr(self.config, "region_extractor_cfg", None) is None and self.region_extractor is not None:
            self.config.region_extractor_cfg = self.region_extractor.config
        if getattr(self.config, "vggt_decoder_cfg", None) is None and self.vggt_decoder is not None:
            self.config.vggt_decoder_cfg = self.vggt_decoder.config
        if getattr(self.config, "depth_tower_cfg", None) is None and self.depth_tower is not None:
            self.config.depth_tower_cfg = self.depth_tower.config
        if getattr(self.config, "depth_projector_cfg", None) is None and self.depth_projector is not None:
            self.config.depth_projector_cfg = self.depth_projector.config
        if getattr(self.config, "points_projector_cfg", None) is None and self.points_projector is not None:
            self.config.points_projector_cfg = self.points_projector.config

    def freezed_module_patch(self):
        """
        Huggingface will call model.train() at each training_step. To ensure the expected behaviors for modules like dropout, batchnorm, etc., we need to call model.eval() for the freezed modules.
        """
        if self.training:
            if self.get_llm() and not getattr(self.config, "tune_language_model", False):
                pass
                # logging.warning("Caution: Your LLM is currently in training mode, ensuring accurate gradient computation. Please be vigilant, particularly regarding BatchNorm and Dropout operations.")
            if self.get_vision_tower() and not getattr(self.config, "tune_vision_tower", False):
                self.get_vision_tower().eval()
            if self.get_mm_projector() and not getattr(self.config, "tune_mm_projector", False) and not getattr(self.config, "tune_points_projector", False):
                self.get_mm_projector().eval()
            if self.get_region_extractor() and not getattr(self.config, "tune_region_extractor", False) and not getattr(self.config, "tune_points_projector", False):
                self.get_region_extractor().eval()
            if self.get_vggt_decoder() and not getattr(self.config, "tune_vggt_decoder", False):
                self.get_vggt_decoder().eval()

            if self.get_depth_tower() and not getattr(self.config, "tune_depth_tower", False):
                self.get_depth_tower().eval()
            if self.get_depth_projector() and not getattr(self.config, "tune_depth_projector", False):
                self.get_depth_projector().eval()
            if self.get_points_projector() and not getattr(self.config, "tune_points_projector", False):
                self.get_points_projector().eval()

    @staticmethod
    def merge_chessboard(x, num_split_h, num_split_w):
        """
        x: b * n * c or b * h * w * c
        out: b * c * h * w
        Assuming x contains num_split**2 sub-squares concatenated along batch dimension, merge the sub-squares back to the original whole square.
        """
        B = x.shape[0]
        if x.dim() == 3:
            N = x.shape[1]
            x = rearrange(x, "b (h w) c -> b c h w", h=int(N**0.5), w=int(N**0.5))

        assert B % (num_split_h * num_split_w) == 0
        b = B // (num_split_h * num_split_w)

        x_merge = torch.cat(
            [
                torch.cat(
                    [x[(i * num_split_w + j) * b : (i * num_split_w + j + 1) * b] for j in range(num_split_w)], dim=-1
                )
                for i in range(num_split_h)
            ],
            dim=-2,
        )

        return x_merge

    @staticmethod
    def split_chessboard(x, num_split_h, num_split_w):
        """
        x: b * c * h * w
        out: b * c * h * w
        Deividing x into num_split**2 sub-squares, and concatenate all the sub-squares on the batch dimension
        """
        B, C, H, W = x.shape
        assert H % num_split_h == 0 and W % num_split_w == 0
        h, w = H // num_split_h, W // num_split_w
        x_split = torch.cat(
            [x[:, :, i * h : (i + 1) * h, j * w : (j + 1) * w] for i in range(num_split_h) for j in range(num_split_w)],
            dim=0,
        )
        return x_split

    def merge_features_for_dynamic_s2(self, image_features, block_sizes):
        scales = self.get_vision_tower().scales
        resize_output_to_scale_idx = self.get_vision_tower().resize_output_to_scale_idx

        image_features_each_image = []
        new_block_sizes = []
        block_cnt = 0
        for block_size_each_image in block_sizes:
            if block_size_each_image is None:
                cur_features = image_features[block_cnt : block_cnt + 1]
                cur_features = rearrange(cur_features, "1 (h w) c -> 1 c h w", h=int(cur_features.shape[1] ** 0.5))
                cur_features = cur_features.repeat(1, len(scales), 1, 1)
                image_features_each_image.append(cur_features)
                new_block_sizes.append((1, 1))
                block_cnt += 1
            else:
                cur_features_each_scale = []
                for scale in scales[:-1]:
                    num_blocks_this_scale = (scale // scales[0]) ** 2
                    cur_features_each_scale.append(
                        self.merge_chessboard(
                            image_features[block_cnt : block_cnt + num_blocks_this_scale],
                            num_split_h=scale // scales[0],
                            num_split_w=scale // scales[0],
                        )
                    )  # 1 * C * H * W
                    block_cnt += num_blocks_this_scale
                num_blocks_last_scale = block_size_each_image[0] * block_size_each_image[1]
                cur_features_each_scale.append(
                    self.merge_chessboard(
                        image_features[block_cnt : block_cnt + num_blocks_last_scale],
                        num_split_h=block_size_each_image[0],
                        num_split_w=block_size_each_image[1],
                    )
                )  # 1 * C * H * W
                block_cnt += num_blocks_last_scale

                # resize and concat features from different scales
                output_size = cur_features_each_scale[resize_output_to_scale_idx].shape[-2:]
                cur_features = torch.cat(
                    [
                        F.interpolate(cur_features_each_scale[i].to(torch.float32), size=output_size, mode="area").to(
                            cur_features_each_scale[i].dtype
                        )
                        for i in range(len(cur_features_each_scale))
                    ],
                    dim=1,
                )
                # cur_features = rearrange(cur_features, "1 c h w -> (h w) c")

                image_features_each_image.append(cur_features)

                if resize_output_to_scale_idx == len(scales) - 1 or resize_output_to_scale_idx == -1:
                    new_block_sizes.append(block_size_each_image)
                else:
                    new_block_sizes.append(
                        (
                            scales[resize_output_to_scale_idx] // scales[0],
                            scales[resize_output_to_scale_idx] // scales[0],
                        )
                    )

        assert block_cnt == len(
            image_features
        ), f"The number of blocks ({block_cnt}) does not match length of image_features ({len(image_features)})!"

        return image_features_each_image, new_block_sizes

    def encode_images(
        self,
        images,
        masks=None,
        depths=None,
        points=None,
        block_sizes: Optional[Optional[Tuple[int, ...]]] = None,
        block_lengths: Optional[Optional[Tuple[int, ...]]] = None,
    ):
        if block_sizes is None:
            block_sizes = [None] * len(images)
        if getattr(self.config, "dynamic_s2", False):
            raise NotImplementedError("Dynamic S2 for RVILA is not implemented yet.")
        else:
            # original nvila-lite
            if self.get_region_extractor() is None:
                image_features = self.get_vision_tower()(images)
                image_features = self.get_mm_projector()(image_features)
                return image_features
            elif self.get_depth_tower() is None and self.get_region_extractor() and self.get_points_projector() is None:
                image_features = self.get_vision_tower()(images)
                assert len(images) == len(masks), f"images: {len(images)}, masks: {len(masks)}"
                mask_features, dummy_mask_features = self.get_region_extractor()(image_features, masks, block_lengths)
                image_features = self.get_mm_projector()(image_features)
                return image_features, mask_features, dummy_mask_features
            elif self.get_depth_tower() is None and self.get_region_extractor() and self.get_points_projector() is not None:
                image_features = self.get_vision_tower()(images)
                image_features_dim = int(image_features.size(1) ** 0.5)
                
                valid_points_idxs = [i for i, x in enumerate(points) if x is not None]
                if len(valid_points_idxs) == 0:
                    lres_points_features = image_features.new_zeros(image_features.shape)
                    print("hit1!")
                else:
                    valid_points_stacked = torch.stack([points[i] for i in valid_points_idxs], dim=0) # b, h, w, c
                    valid_points_stacked = valid_points_stacked.permute(0, 3, 1, 2)  # Move channel to second dimension
                    lres_points = torch.nn.functional.interpolate(
                        valid_points_stacked, size=(image_features_dim, image_features_dim), mode="area"
                    )
                    lres_flattened_points = rearrange(lres_points.permute(0, 2, 3, 1), "b h w c -> b (h w) c")
                    lres_flattened_points = lres_flattened_points.to(self.get_points_projector().device)
                    _lres_points_features = self.get_points_projector()(lres_flattened_points)

                    # lres_points_features = image_features.new_zeros(image_features.shape)
                    # lres_points_features[torch.as_tensor(valid_points_idxs, device=lres_points_features.device)] = _lres_points_features
                    valid_points_idxs_tensor = torch.as_tensor(valid_points_idxs, device=image_features.device, dtype=torch.long)
                    lres_points_features = torch.zeros_like(image_features)
                    lres_points_features = lres_points_features.index_put((valid_points_idxs_tensor,), _lres_points_features, accumulate=False)

                    # print("hit2!")
                # torch.distributed.breakpoint()
                # total_norm = sum(p.norm().item() for p in self.get_points_projector().layers.parameters())
                # print(f"[projector] weight norm: {total_norm:.12f}") 

                # m = self.get_points_projector().layers  # the exact module you mean

                # Combined L2 of all parameters (correct and robust):
                # total_l2 = torch.sqrt(sum((p**2).sum() for p in m.parameters()))
                # print("TOTAL ||θ||:", total_l2.item())

                # print("mm projector params: ", sum(p.sum() for p in self.get_mm_projector().layers.parameters())*1000)
                # print("region extractor params: ", sum(p.sum() for p in self.get_region_extractor().projector.parameters()))
                # if self.config.get("enable_points", True):
                if getattr(self.config, "add_pe", True):
                    image_features = image_features + lres_points_features
                    print("Adding features from points")
                else:
                    print("Not adding features from points")

                assert len(images) == len(masks), f"images: {len(images)}, masks: {len(masks)}"
                mask_features, dummy_mask_features = self.get_region_extractor()(image_features, masks, block_lengths)
                image_features = self.get_mm_projector()(image_features)
                # if len(points) == 0 or len(valid_points_idxs) == 0:
                #     dummy_flattened_points = image_features.new_zeros(1, 1, 3)
                #     dummy_points_features = self.get_points_projector()(dummy_flattened_points)
                # else:
                #     dummy_points_features = None
                # force use dummy_points_features
                dummy_flattened_points = image_features.new_zeros(1, 1, 3)
                dummy_points_features = self.get_points_projector()(dummy_flattened_points)
                return image_features, mask_features, dummy_mask_features, dummy_points_features
            elif self.get_depth_tower() is not None and self.get_region_extractor() is not None:
                print("hit3!")
                image_features = self.get_vision_tower()(images)
                assert len(images) == len(masks), f"images: {len(images)}, masks: {len(masks)}"
                mask_features, dummy_mask_features = self.get_region_extractor()(image_features, masks, block_lengths)
                image_features = self.get_mm_projector()(image_features)
                if len(depths) == 0:
                    dummy = torch.zeros(images[0].shape, dtype=images[0].dtype, device=images[0].device)[None]
                    dummy_depth_features = self.get_depth_tower()(dummy)
                    dummy_depth_features = self.get_depth_projector()(dummy_depth_features)
                    depth_features = None
                else:
                    depth_features = self.get_depth_tower()(depths)
                    depth_features = self.get_depth_projector()(depth_features)
                    dummy_depth_features = None
                return image_features, mask_features, dummy_mask_features, depth_features, dummy_depth_features


    ## @yunhao: is there a better way to handle function call and attributes for llm?
    ## support beam search
    def _temporary_reorder_cache(self, past_key_values, sorted_idx):
        return self.get_llm()._temporary_reorder_cache(past_key_values, sorted_idx)

    def get_input_embeddings(self):
        return self.get_llm().get_input_embeddings()

    def get_output_embeddings(self):
        return self.get_llm().get_output_embeddings()

    def resize_token_embeddings(self, embed_size):
        self.get_llm().resize_token_embeddings(embed_size)


class LlavaMetaForCausalLM(ABC):
    def _embed(
        self,
        input_ids: torch.Tensor,
        media: Dict[str, List[torch.Tensor]],
        media_config: Dict[str, Dict[str, Any]],
        labels: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        ignore_consumed_warning=False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        labels = labels if labels is not None else torch.full_like(input_ids, IGNORE_INDEX)
        attention_mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)

        PROCESS_GROUP_MANAGER = get_pg_manager()
        if PROCESS_GROUP_MANAGER is not None:
            for name in media:
                self.encoders[name].end_tokens = None

        # Extract text and media embeddings
        text_embeds = self.llm.model.embed_tokens(input_ids)
        media_embeds = self.__embed_media_tokens(media, media_config)

        print(f"mask_embeds: {len(media_embeds['mask'])}")

        if PROCESS_GROUP_MANAGER is not None:
            media_embeds_video = []
            for i, images in enumerate(media_embeds["video"]):
                num_video_frame = media["video"][i].shape[0]
                if False:  # self.encoders["video"].pool_sizes:
                    pool_size = self.encoders["video"].pool_sizes[0][0]
                    num_video_frame = num_video_frame // pool_size * pool_size
                media_embeds_video += torch.unbind(images.reshape(num_video_frame, -1, images.shape[-1]))
            media_embeds["video"] = deque(media_embeds_video)

        # This is a workaround to make sure the dummy embeddings are consumed
        while media_embeds.get("dummy"):
            dummy_embed = media_embeds["dummy"].popleft()
            text_embeds += torch.sum(dummy_embed) * 0

        while media_embeds.get("dummy_mask"):
            dummy_mask_embed = media_embeds["dummy_mask"].popleft()
            text_embeds += torch.sum(dummy_mask_embed) * 0

        while media_embeds.get("dummy_depth"):
            dummy_depth_embed = media_embeds["dummy_depth"].popleft()
            text_embeds += torch.sum(dummy_depth_embed) * 0

        while media_embeds.get("dummy_points"):
            dummy_points_embed = media_embeds["dummy_points"].popleft()
            text_embeds += torch.sum(dummy_points_embed) * 0

        # Remove padding
        batch_size = labels.shape[0]
        text_embeds = [text_embeds[k][attention_mask[k]] for k in range(batch_size)]
        labels = [labels[k][attention_mask[k]] for k in range(batch_size)]

        # Build inverse mapping from token ID to media name
        media_tokens = {}
        for name, token_id in self.tokenizer.media_token_ids.items():
            media_tokens[token_id] = name

        # Fuse text and media embeddings
        image_idx = 0
        depth_idx = 0
        inputs_m, labels_m, vggt_masks_m = [], [], []

        for k in range(batch_size):
            inputs_mk, labels_mk, vggt_masks_mk = [], [], []
            pos = 0
            while pos < len(labels[k]):
                # if input_ids[k][pos].item() == self.tokenizer.box_start_id:
                #     print("hitting box start")
                #     torch.distributed.breakpoint()
                if input_ids[k][pos].item() in media_tokens:
                    end = pos + 1
                    name = media_tokens[input_ids[k][pos].item()] if PROCESS_GROUP_MANAGER is None else "video"
                    try:
                        input = media_embeds[name].popleft()
                    except:
                        print(f"media_embeds: {name}")
                        dist.breakpoint()
                    label = torch.full([input.shape[0]], IGNORE_INDEX, device=labels[k].device, dtype=labels[k].dtype)

                    if name == "image":
                        # TODO: should support video case later
                        # print(media_config["image"]["spatial_feature_block_lengths"])
                        vggt_loss_type = getattr(self.config, "vggt_loss_type", None)
                        if vggt_loss_type == "pi3_direct":
                            total = 0
                            for block_idx, length in enumerate(media_config["image"]["spatial_feature_block_lengths"]):
                                total += length
                                if image_idx < total:
                                    break
                            is_vggt_token = ("vggt_feature" in media and media["vggt_feature"][block_idx] is not None)
                            vggt_mask = torch.full([input.shape[0]], 1 if is_vggt_token else 0, device=labels[k].device, dtype=labels[k].dtype)
                            image_idx += 1
                        elif vggt_loss_type == "pi3_direct_linear" or vggt_loss_type == "pi3_direct_linear_nocamera":
                            # torch.distributed.breakpoint()
                            is_vggt_token = ("vggt_feature" in media and media["vggt_feature"][image_idx] is not None)
                            vggt_mask = torch.full([input.shape[0]], 1 if is_vggt_token else 0, device=labels[k].device, dtype=labels[k].dtype)
                            image_idx += 1
                            assert len(media_embeds["image"])+image_idx == len(media["vggt_feature"]), f"image: {len(media_embeds['image'])}, vggt_feature: {len(media['vggt_feature'])}"

                        elif vggt_loss_type == "dino_direct" or vggt_loss_type == "dino_direct_no_proj":
                            # all images will be used for perception loss
                            vggt_mask = torch.full([input.shape[0]], 1, device=labels[k].device, dtype=labels[k].dtype)
                            image_idx += 1

                        elif vggt_loss_type == "self_contrastive":
                            is_vggt_token = ("vggt_feature" in media and media["vggt_feature"][image_idx] is not None)
                            vggt_mask = torch.full([input.shape[0]], 1 if is_vggt_token else 0, device=labels[k].device, dtype=labels[k].dtype)
                            image_idx += 1
                            # assert len(media_embeds["image"])+image_idx == len(media["vggt_feature"]), f"image: {len(media_embeds['image'])}, vggt_feature: {len(media['vggt_feature'])}"

                        else:
                            vggt_mask = torch.full([input.shape[0]], 0, device=labels[k].device, dtype=labels[k].dtype)
                            image_idx += 1

                    elif name == "depth" and vggt_loss_type == "pi3_direct_linear_depth":
                        is_vggt_token = ("vggt_feature" in media and media["vggt_feature"][depth_idx] is not None)
                        vggt_mask = torch.full([input.shape[0]], 1 if is_vggt_token else 0, device=labels[k].device, dtype=labels[k].dtype)
                        depth_idx += 1
                        assert len(media_embeds["depth"])+depth_idx == len(media["vggt_feature"]), f"depth: {len(media_embeds['depth'])}, vggt_feature: {len(media['vggt_feature'])}"
                    else:
                        # should be 0 for other media types
                        vggt_mask = torch.full([input.shape[0]], 0, device=labels[k].device, dtype=labels[k].dtype)

                else:
                    end = pos
                    while end < len(labels[k]) and input_ids[k][end].item() not in media_tokens:
                        end += 1
                    input = text_embeds[k][pos:end]
                    label = labels[k][pos:end]
                    vggt_mask = torch.full([input.shape[0]], 0, device=labels[k].device, dtype=labels[k].dtype)
                inputs_mk.append(input)
                labels_mk.append(label)
                vggt_masks_mk.append(vggt_mask)
                pos = end
            inputs_m.append(torch.cat(inputs_mk, dim=0))
            labels_m.append(torch.cat(labels_mk, dim=0))
            vggt_masks_m.append(torch.cat(vggt_masks_mk, dim=0))
        inputs, labels, vggt_masks = inputs_m, labels_m, vggt_masks_m

        # Check if all media embeddings are consumed
        for name in media_embeds:
            if media_embeds[name] and not ignore_consumed_warning:
                if name == "perception_features":
                    continue
                if name == "mask":
                    print(f"Not all mask embeddings are consumed, but it's okay if truncated")
                else:
                    raise ValueError(f"Not all {name} embeddings are consumed!")

        # Truncate sequences to `model_max_length` as media embeddings are inserted
        inputs, labels, vggt_masks = self.__truncate_sequence(inputs, labels, vggt_masks)

        # Pad sequences to the longest one in the batch
        return self.__batchify_sequence(inputs, labels, vggt_masks)

    def __embed_media_tokens(
        self,
        media: Dict[str, List[torch.Tensor]],
        media_config: Dict[str, Dict[str, Any]],
    ) -> Dict[str, List[torch.Tensor]]:
        embeds = defaultdict(deque)
        media_keys = [_key for _key in media.keys() if _key not in ["mask", "vggt_feature", "depth", "points"]]
        for name in media_keys:
            if self.training:
                # Gather metainfo of media objects from all ranks
                info = [{"shape": tensor.shape, "dtype": tensor.dtype} for tensor in media.get(name, [])]
                infos = list(chain(*distributed.all_gather(info)))

                # The entire batch does not contain any media objects of this type.
                if not infos:
                    continue

                # Create a dummy tensor to ensure the encoder is called, otherwise the training will hang.
                if media.get(name) is None or len(media[name]) == 0:
                    dummy = torch.zeros(infos[0]["shape"], dtype=infos[0]["dtype"], device=self.device)
                    # Also add a dummy block_sizes
                    if name == "image" and "block_sizes" in media_config[name]:
                        media_config[name]["block_sizes"].append(None)
                        media_config[name]["block_lengths"] = [1]
                    if self.get_region_extractor() is not None and self.get_depth_tower() is None and self.get_points_projector() is None:
                        dummy_image_features, _, dummy_mask_features = self.encoders[name](
                            [dummy], [None], media_config[name]
                        )
                        embeds["dummy"].extend(dummy_image_features)
                        embeds["dummy_mask"].extend(dummy_mask_features)
                    elif self.get_region_extractor() is not None and self.get_depth_tower() is None and self.get_points_projector() is not None:
                        dummy_image_features, _, dummy_mask_features, dummy_points_features = self.encoders[name].forward_points(
                            [dummy], [None], [], media_config[name]
                        )
                        embeds["dummy"].extend(dummy_image_features)
                        embeds["dummy_mask"].extend(dummy_mask_features)
                        embeds["dummy_points"].extend(dummy_points_features)
                    elif self.get_region_extractor() is not None and self.get_depth_tower() is not None:
                        dummy_image_features, _, dummy_mask_features, _, dummy_depth_features = self.encoders[name].forward_depth(
                            [dummy], [None], [], media_config[name]
                        )
                        embeds["dummy"].extend(dummy_image_features)
                        embeds["dummy_mask"].extend(dummy_mask_features)
                        embeds["dummy_depth"].extend(dummy_depth_features)
                        print("Doing dummy input because no image in this batch")
                    else:
                        dummy_image_features = self.encoders[name].forward_nvila(
                            [dummy], media_config[name]
                        )
                        embeds["dummy"].extend(dummy_image_features)
                    continue

            if name == "image":
                assert len(media[name]) == len(media["mask"]), f"media image: {len(media[name])}, media mask: {len(media['mask'])}"
                if self.get_region_extractor() is not None and self.get_depth_tower() is None and self.get_points_projector() is None:
                    image_features, mask_features, dummy_mask_features = self.encoders[name](
                        media[name], media["mask"], media_config[name]
                    )
                    embeds["image"] = deque(image_features)
                    embeds["mask"] = deque(mask_features)
                    if len(mask_features) == 0:
                        embeds["dummy_mask"].extend(dummy_mask_features)
                elif self.get_region_extractor() is not None and self.get_depth_tower() is None and self.get_points_projector() is not None:
                    image_features, mask_features, dummy_mask_features, dummy_points_features = self.encoders[name].forward_points(
                        media[name], media["mask"], media["points"], media_config[name]
                    )
                    embeds["image"] = deque(image_features)
                    embeds["mask"] = deque(mask_features)
                    # force use dummy_features
                    embeds["dummy_mask"].extend(dummy_mask_features)
                    embeds["dummy_points"].extend(dummy_points_features)
                    # if len(mask_features) == 0:
                    #     embeds["dummy_mask"].extend(dummy_mask_features)
                    # if len(dummy_points_features) == 0:
                    #     embeds["dummy_points"].extend(dummy_points_features)
                elif self.get_region_extractor() is not None and self.get_depth_tower() is not None:
                    image_features, mask_features, dummy_mask_features, depth_features, dummy_depth_features = self.encoders[name].forward_depth(
                        media[name], media["mask"], media["depth"], media_config[name]
                    )
                    embeds["image"] = deque(image_features)
                    embeds["mask"] = deque(mask_features)
                    embeds["depth"] = deque(depth_features)
                    if len(mask_features) == 0:
                        embeds["dummy_mask"].extend(dummy_mask_features)
                    if len(depth_features) == 0:
                        embeds["dummy_depth"].extend(dummy_depth_features)
                else:
                    # NOTE(anchiehc): this is a hack to backward support nvila
                    image_features = self.encoders[name].forward_nvila(media[name], media_config[name])
                    embeds["image"] = deque(image_features)

        return embeds

    def __truncate_sequence(
        self, inputs: List[torch.Tensor], labels: List[torch.Tensor], vggt_masks: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and any(len(input) > self.tokenizer.model_max_length for input in inputs):
            warnings.warn(f"Truncating sequences to `model_max_length` ({self.tokenizer.model_max_length}).")
            inputs = [input[: self.tokenizer.model_max_length] for input in inputs]
            labels = [label[: self.tokenizer.model_max_length] for label in labels]
            vggt_masks = [vggt_mask[: self.tokenizer.model_max_length] for vggt_mask in vggt_masks]
        return inputs, labels, vggt_masks

    def __batchify_sequence(
        self, inputs: List[torch.Tensor], labels: List[torch.Tensor], vggt_masks: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = len(inputs)
        device = inputs[0].device
        hidden_size = inputs[0].shape[1]
        max_length = max(inputs[k].shape[0] for k in range(batch_size))
        attention_mask = torch.ones((batch_size, max_length), dtype=torch.bool, device=device)

        inputs_p, labels_p, vggt_masks_p = [], [], []
        for k in range(batch_size):
            size_pk = max_length - inputs[k].shape[0]
            inputs_pk = torch.zeros((size_pk, hidden_size), dtype=inputs[k].dtype, device=device)
            labels_pk = torch.full((size_pk,), IGNORE_INDEX, dtype=labels[k].dtype, device=device)
            vggt_masks_pk = torch.full((size_pk,), 0, dtype=vggt_masks[k].dtype, device=device)
            if self.tokenizer.padding_side == "right":
                attention_mask[k, inputs[k].shape[0] :] = False
                inputs_pk = torch.cat([inputs[k], inputs_pk], dim=0)
                labels_pk = torch.cat([labels[k], labels_pk], dim=0)
                vggt_masks_pk = torch.cat([vggt_masks[k], vggt_masks_pk], dim=0)
            else:
                attention_mask[k, : -inputs[k].shape[0]] = False
                inputs_pk = torch.cat([inputs_pk, inputs[k]], dim=0)
                labels_pk = torch.cat([labels_pk, labels[k]], dim=0)
                vggt_masks_pk = torch.cat([vggt_masks_pk, vggt_masks[k]], dim=0)
            inputs_p.append(inputs_pk)
            labels_p.append(labels_pk)
            vggt_masks_p.append(vggt_masks_pk)

        inputs = torch.stack(inputs_p, dim=0)
        labels = torch.stack(labels_p, dim=0)
        vggt_masks = torch.stack(vggt_masks_p, dim=0)
        return inputs, labels, attention_mask, vggt_masks

    def repack_multimodal_data(self, inputs_embeds, attention_mask, position_ids, labels, vggt_masks):
        # Handle sequence parallelism
        PROCESS_GROUP_MANAGER = get_pg_manager()

        # We do re-sharding instead of packing here to ensure the sequence length is the same across all ranks.
        if PROCESS_GROUP_MANAGER is not None:
            raise NotImplementedError("Sequence parallelism is not supported for vggt_masks")
            sp_degree = PROCESS_GROUP_MANAGER.sp_degree
            sp_rank = PROCESS_GROUP_MANAGER.sp_rank
            sp_group = PROCESS_GROUP_MANAGER.sp_pg
            ring_degree = PROCESS_GROUP_MANAGER.ring_degree
            ring_rank = PROCESS_GROUP_MANAGER.ring_rank
            ring_type = PROCESS_GROUP_MANAGER.ring_type
            ulysses_degree = PROCESS_GROUP_MANAGER.ulysses_degree
            ulysses_rank = PROCESS_GROUP_MANAGER.ulysses_rank

            bs, shard_seqlen = position_ids.shape
            sp_seq_len = [torch.zeros(1, dtype=torch.int64, device=position_ids.device) for _ in range(sp_degree)]
            dist.all_gather(sp_seq_len, torch.tensor(shard_seqlen, device=position_ids.device), group=sp_group)
            sp_seq_len_cat = torch.cat(sp_seq_len, dim=0)

            if sp_rank == 0:
                original_start_id = 0
            else:
                original_start_id = torch.sum(sp_seq_len_cat[:sp_rank]).item()
            original_end_id = torch.sum(sp_seq_len_cat[: sp_rank + 1]).item()

            # Gather attention_mask, position_ids, labels and input_embeds
            all_inputs_embeds = torch.zeros(
                bs,
                torch.sum(sp_seq_len_cat),
                inputs_embeds.shape[-1],
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            ).contiguous()
            all_inputs_embeds[:, original_start_id:original_end_id, :] += inputs_embeds
            dist.barrier(group=sp_group)
            dist.all_reduce(all_inputs_embeds, group=sp_group)
            dist.barrier(group=sp_group)

            attention_mask_list = [
                torch.zeros((bs, sp_seq_len[i]), dtype=attention_mask.dtype, device=attention_mask.device)
                for i in range(sp_degree)
            ]
            position_ids_list = [
                torch.zeros((bs, sp_seq_len[i]), dtype=position_ids.dtype, device=position_ids.device)
                for i in range(sp_degree)
            ]
            labels_list = [
                torch.zeros((bs, sp_seq_len[i]), dtype=labels.dtype, device=labels.device) for i in range(sp_degree)
            ]

            dist.all_gather(attention_mask_list, attention_mask, group=sp_group)
            dist.all_gather(position_ids_list, position_ids, group=sp_group)
            dist.all_gather(labels_list, labels, group=sp_group)

            effective_seqlen_list = [attention_mask_list[i].sum(dim=-1) for i in range(sp_degree)]
            effective_seqlen = torch.stack(effective_seqlen_list, dim=-1)
            effective_seqlen_batch_list = torch.unbind(effective_seqlen, dim=0)

            global_attention_mask_list = []
            global_position_ids_list = []
            global_labels_list = []
            global_inputs_embeds_list = []
            for i in range(bs):
                global_attention_mask_batch_list = []
                global_position_ids_batch_list = []
                global_labels_batch_list = []
                global_inputs_embeds_batch_list = []
                for j in range(sp_degree):
                    eff_len = effective_seqlen_batch_list[i][j]
                    prev_len = torch.sum(sp_seq_len_cat[:j]).item() if j > 0 else 0

                    global_attention_mask_batch_list.append(attention_mask_list[j][i, :eff_len])
                    global_position_ids_batch_list.append(position_ids_list[j][i, :eff_len])
                    global_labels_batch_list.append(labels_list[j][i, :eff_len])
                    global_inputs_embeds_batch_list.append(all_inputs_embeds[i, prev_len : prev_len + eff_len, :])
                global_attention_mask_list.append(torch.cat(global_attention_mask_batch_list, dim=0))
                global_position_ids_list.append(torch.cat(global_position_ids_batch_list, dim=0))
                global_labels_list.append(torch.cat(global_labels_batch_list, dim=0))
                global_inputs_embeds_list.append(torch.cat(global_inputs_embeds_batch_list, dim=0))

                global_attention_mask = torch.nn.utils.rnn.pad_sequence(
                    global_attention_mask_list, batch_first=True, padding_value=False
                )
                global_position_ids = torch.nn.utils.rnn.pad_sequence(
                    global_position_ids_list, batch_first=True, padding_value=-1
                )
                global_labels = torch.nn.utils.rnn.pad_sequence(
                    global_labels_list, batch_first=True, padding_value=IGNORE_INDEX
                )
                global_inputs_embeds = torch.nn.utils.rnn.pad_sequence(
                    global_inputs_embeds_list, batch_first=True, padding_value=0
                )

            # Re-shard the inputs
            if ring_degree > 1:
                total_effective_seqlen = torch.sum(effective_seqlen, dim=1)
                new_seqlen_per_rank = total_effective_seqlen // sp_degree
                assert torch.all(
                    total_effective_seqlen % sp_degree == 0
                ), "total_effective_seqlen must be divisible by sp_degree"

                max_new_seqlen = torch.max(new_seqlen_per_rank).item()

                new_attention_mask = torch.zeros(
                    (bs, max_new_seqlen), dtype=global_attention_mask.dtype, device=global_attention_mask.device
                )
                new_position_ids = torch.zeros(
                    (bs, max_new_seqlen), dtype=global_position_ids.dtype, device=global_position_ids.device
                )
                new_labels = torch.full(
                    (bs, max_new_seqlen), IGNORE_INDEX, dtype=global_labels.dtype, device=global_labels.device
                )
                new_inputs_embeds = torch.zeros(
                    (bs, max_new_seqlen, global_inputs_embeds.shape[-1]),
                    dtype=global_inputs_embeds.dtype,
                    device=global_inputs_embeds.device,
                )

                if ring_type == "ring_varlen":
                    for i in range(bs):
                        start_idx = new_seqlen_per_rank[i] * sp_rank
                        end_idx = start_idx + new_seqlen_per_rank[i]
                        new_attention_mask[i, : new_seqlen_per_rank[i]] = global_attention_mask[i, start_idx:end_idx]
                        new_position_ids[i, : new_seqlen_per_rank[i]] = global_position_ids[i, start_idx:end_idx]
                        new_labels[i, : new_seqlen_per_rank[i]] = global_labels[i, start_idx:end_idx]
                        new_inputs_embeds[i, : new_seqlen_per_rank[i], :] = global_inputs_embeds[
                            i, start_idx:end_idx, :
                        ]
                elif ring_type == "zigzag_ring_varlen":
                    chunk_size = total_effective_seqlen // (2 * sp_degree)
                    for i in range(bs):
                        # Zigzag pattern indices
                        if sp_degree == ring_degree:
                            forward_rank_idx = sp_rank
                            backward_rank_idx = 2 * sp_degree - sp_rank - 1
                        else:
                            ulysses_offset = ulysses_rank * ring_degree * 2
                            forward_rank_idx = ring_rank + ulysses_offset
                            backward_rank_idx = sp_degree - ring_rank - 1 + ulysses_offset

                        # Calculate start and end indices for the forward and backward zigzag
                        start_idx_fwd = forward_rank_idx * chunk_size[i]
                        end_idx_fwd = start_idx_fwd + chunk_size[i]

                        start_idx_bwd = backward_rank_idx * chunk_size[i]
                        end_idx_bwd = start_idx_bwd + chunk_size[i]

                        # Fill new tensors with zigzag data
                        new_attention_mask[i, : chunk_size[i]] = global_attention_mask[i, start_idx_fwd:end_idx_fwd]
                        new_attention_mask[i, chunk_size[i] : 2 * chunk_size[i]] = global_attention_mask[
                            i, start_idx_bwd:end_idx_bwd
                        ]

                        new_position_ids[i, : chunk_size[i]] = global_position_ids[i, start_idx_fwd:end_idx_fwd]
                        new_position_ids[i, chunk_size[i] : 2 * chunk_size[i]] = global_position_ids[
                            i, start_idx_bwd:end_idx_bwd
                        ]

                        new_labels[i, : chunk_size[i]] = global_labels[i, start_idx_fwd:end_idx_fwd]
                        new_labels[i, chunk_size[i] : 2 * chunk_size[i]] = global_labels[i, start_idx_bwd:end_idx_bwd]

                        new_inputs_embeds[i, : chunk_size[i], :] = global_inputs_embeds[i, start_idx_fwd:end_idx_fwd, :]
                        new_inputs_embeds[i, chunk_size[i] : 2 * chunk_size[i], :] = global_inputs_embeds[
                            i, start_idx_bwd:end_idx_bwd, :
                        ]
                else:
                    raise ValueError(f"Invalid ring_type: {ring_type}")
            else:
                global_seq_len = global_attention_mask.shape[-1]
                seq_len_sharded = global_seq_len // sp_degree
                start_idx_reshard = seq_len_sharded * sp_rank
                end_idx_reshard = start_idx_reshard + seq_len_sharded if sp_rank < sp_degree - 1 else global_seq_len

                new_attention_mask = torch.narrow(
                    global_attention_mask, 1, start_idx_reshard, end_idx_reshard - start_idx_reshard
                )
                new_position_ids = torch.narrow(
                    global_position_ids, 1, start_idx_reshard, end_idx_reshard - start_idx_reshard
                )
                new_labels = torch.narrow(global_labels, 1, start_idx_reshard, end_idx_reshard - start_idx_reshard)
                new_inputs_embeds = torch.narrow(
                    global_inputs_embeds, 1, start_idx_reshard, end_idx_reshard - start_idx_reshard
                )

            return new_inputs_embeds, new_attention_mask, new_position_ids, new_labels

        device = inputs_embeds.device
        batch_size = inputs_embeds.shape[0]
        seqlens = [attention_mask[k].sum().item() for k in range(batch_size)]

        # Pack all sequences together
        inputs_embeds_p = [inputs_embeds[k][attention_mask[k]] for k in range(batch_size)]
        attention_mask_p = [torch.ones(seqlens[k], dtype=torch.int, device=device) for k in range(batch_size)]
        position_ids_p = [torch.arange(seqlens[k], dtype=torch.int, device=device) for k in range(batch_size)]
        labels_p = [labels[k][attention_mask[k]] for k in range(batch_size)]
        vggt_masks_p = [vggt_masks[k][attention_mask[k]] for k in range(batch_size)]

        # Add one dummy token at the end of the packed sequence to ensure that `_get_unpacked_data` will be called
        inputs_embeds_p.append(torch.zeros(1, inputs_embeds.shape[-1], dtype=inputs_embeds.dtype, device=device))
        attention_mask_p.append(torch.tensor([0], dtype=torch.int, device=device))
        position_ids_p.append(torch.tensor([0], dtype=torch.int, device=device))
        labels_p.append(torch.tensor([IGNORE_INDEX], dtype=torch.int, device=device))
        vggt_masks_p.append(torch.tensor([0], dtype=torch.int, device=device))

        # Mask the first token of each sequence to avoid contamination
        for label in labels_p:
            label[0] = IGNORE_INDEX

        # Batch the data
        inputs_embeds_p = torch.cat(inputs_embeds_p, dim=0).unsqueeze(0)
        attention_mask_p = torch.cat(attention_mask_p, dim=0).unsqueeze(0)
        position_ids_p = torch.cat(position_ids_p, dim=0).unsqueeze(0)
        labels_p = torch.cat(labels_p, dim=0).unsqueeze(0)
        vggt_masks_p = torch.cat(vggt_masks_p, dim=0).unsqueeze(0)

        if hasattr(
            self, "pad_to_multiple_of"
        ):  # related to quantization, please refer to ModelArguments for more information.
            assert len(labels_p.shape) == 2
            batch_size, max_length, cur_length = labels_p.shape[0], labels_p.shape[1], labels_p.shape[1]
            hidden_size = inputs_embeds_p.shape[-1]

            if max_length % self.pad_to_multiple_of != 0:
                max_length = ((max_length // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of
                difference = max_length - cur_length

                inputs_embeds_p = torch.cat(
                    (
                        inputs_embeds_p,
                        torch.full((batch_size, difference, hidden_size), self.llm.pad_token_id).to(inputs_embeds_p),
                    ),
                    dim=1,
                )
                labels_p = torch.cat((labels_p, torch.full((batch_size, difference), IGNORE_INDEX).to(labels_p)), dim=1)
                attention_mask_p = torch.cat(
                    (
                        attention_mask_p,
                        torch.zeros((batch_size, difference), dtype=torch.bool).to(attention_mask_p),
                    ),
                    dim=1,
                )
                position_ids_p = torch.cat(
                    (position_ids_p, torch.full((batch_size, difference), -1).to(position_ids_p)), dim=1
                )

        return inputs_embeds_p, attention_mask_p, position_ids_p, labels_p, vggt_masks_p

    def get_xgr_logits_processor(self, response_format: ResponseFormat) -> List[LogitsProcessor]:
        # Convert response format to logits processor
        import xgrammar as xgr

        logging.info("[XGrammar] Compiling grammar for contrained output")

        if self.grammar_compiler is None:
            # logging.info(f"[XGrammar] {self.tokenizer}, {self.tokenizer.vocab_size}, {self.vocab_size}")
            self.grammar_compiler = xgr.GrammarCompiler(
                xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.vocab_size)
            )

        if response_format.type == "json_schema":
            compiled_grammar = self.grammar_compiler.compile_json_schema(
                response_format.json_schema.schema_,
                indent=2,
            )
        else:
            compiled_grammar = self.grammar_compiler.compile_builtin_json_grammar()

        return [xgr.contrib.hf.LogitsProcessor(compiled_grammar)]

    def init_depth_model(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        depth_processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf")
        depth_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf")
        return depth_processor, depth_model

    def init_vggt_model(self):
        # add vggt library path to sys.path
        import sys
        sys.path.append("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA")
        from external.vggt.vggt.models.vggt import VGGT
        print(f"Initializing VGGT model....")
        vggt_model = VGGT.from_pretrained("facebook/VGGT-1B")
        vggt_model.to(self.vision_tower.device).eval()
        print(f"VGGT model initialized on {self.vision_tower.device}")
        return vggt_model

    def init_pi3_model(self):
        import sys
        sys.path.append("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA")
        from external.Pi3.pi3.models.pi3 import Pi3
        print(f"Initializing Pi3 model....")
        pi3_model = Pi3.from_pretrained("yyfz233/Pi3")
        pi3_model.to(self.vision_tower.device).eval()
        print(f"Pi3 model initialized on {self.vision_tower.device}")
        return pi3_model

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Optional[torch.FloatTensor] = None,
        media: Optional[Dict[str, List[torch.Tensor]]] = None,
        media_config: Dict[str, Dict[str, Any]] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        **generation_kwargs,
    ):
        inputs_embeds, _, attention_mask, _ = self._embed(input_ids, media, media_config, None, attention_mask)
        return self.llm.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **generation_kwargs)

    @torch.inference_mode()
    def generate_content(
        self,
        prompt: Union[str, List],
        generation_config: Optional[GenerationConfig] = None,
        response_format: Optional[ResponseFormat] = None,
        return_image_hidden: bool = False,
        use_depth: bool = True,
        use_points: bool = False,
        init_vggt_model: bool = False,
        init_pi3_model: bool = False,
        init_depth_model: bool = True,
        streaming_cot: bool = False,
        cot_return_full_output: bool = False,
        append_cot_prefix: bool = False,
    ) -> str:
        dtype = self.config.model_dtype
        if isinstance(dtype, str):
            dtype = eval(dtype)

        # if self.get_points_projector() is not None and use_points and init_vggt_model:
        #     if not hasattr(self, "vggt_model"):
        #         self.vggt_model = self.init_vggt_model()

        # if self.get_points_projector() is not None and use_points and init_pi3_model:
        #     if not hasattr(self, "pi3_model"):
        #         self.pi3_model = self.init_pi3_model()
        
        for items in prompt:
            if isinstance(items, Video) or use_points:
                use_depth = False
                use_points = True
        if use_points:
            if not hasattr(self, "pi3_model"):
                self.pi3_model = self.init_pi3_model()

        # TODO(zhijianl): Support directly taking conversation as input
        conversation = [{"from": "human", "value": prompt}]

        # Convert response format to logits processor
        if response_format:
            xgr_logits_processor = self.get_xgr_logits_processor(response_format)
        else:
            xgr_logits_processor = None

        # Extract media from the conversation
        # TODO (extract and preprocess should be done together, as the preprocess of image and video can be different, i.e. when dynamic res is used)
        media = extract_media(conversation, self.config, append_cot_prefix=(streaming_cot and append_cot_prefix))

        # to compat with SVILA, check if depth is provided / provide if not
        if self.get_points_projector() is not None and "depth" not in media and use_depth:
            # if no depth model then init one
            if not hasattr(self, "depth_estimator"):
                self.depth_processor, self.depth_estimator = self.init_depth_model()
                self.depth_estimator.to(self.vision_tower.device)

            for pil_image in media["image"]:
                if pil_image.mode != "RGB":
                    pil_image = pil_image.convert("RGB")
                depth_inputs = self.depth_processor(images=pil_image, return_tensors="pt").to(
                    self.depth_estimator.device
                )
                raw_depth = self.depth_estimator(**depth_inputs)
                post_depth = self.depth_processor.post_process_depth_estimation(
                    raw_depth,
                    target_sizes=[(pil_image.height, pil_image.width)],
                )[0]["predicted_depth"]

                normed_depth = (1 - (post_depth - post_depth.min()) / (post_depth.max() - post_depth.min())) * 255.0
                normed_depth = normed_depth.cpu().numpy().astype(np.uint8)
                media["depth"].append(PIL.Image.fromarray(normed_depth))
                print("Appended depth to media.")

        # Process media
        media_config = defaultdict(dict)
        media_keys = list(media.keys())
        for name in media_keys:

            if name == "points":
                # from llava.mm_utils import dynamic_process_xyzs, process_xyzs
                media["points"] = check_and_resize_pointmaps(media["points"], media["image"])
                if self.config.normalize_points:
                    media["points"] = normalize_list_of_coords(media["points"])
                self.config.image_processor = self.vision_tower.image_processor
                processed_xyzs = process_xyzs(media["points"], self.config.image_processor, self.config).to(dtype)
                media["points"] = [point for point in processed_xyzs]

            elif name == "image":
                if len(media["image"]) == 1 and self.config.image_aspect_ratio in ["dynamic", "dynamic_s2"]:

                    self.config.image_processor = self.vision_tower.image_processor
                    if self.config.image_aspect_ratio == "dynamic":
                        image_hw_list = [(image.height, image.width) for image in media["image"]]
                        images = process_image(media["image"][0], self.config, None, enable_dynamic_res=True).to(dtype)
                        conversation[0]["value"] = conversation[0]["value"].replace(
                            DEFAULT_IMAGE_TOKEN, f"{DEFAULT_IMAGE_TOKEN}\n" * images.shape[0]
                        )
                        print(f"Number of tiles: {images.shape[0]}")
                        block_lengths = [images.shape[0]]
                    else:
                        if type(self.config.s2_scales) is str:
                            self.config.s2_scales = list(map(int, self.config.s2_scales.split(",")))
                        images, block_sizes = process_image(
                            media["image"][0], self.config, None, enable_dynamic_s2=True
                        )
                        images = images.to(dtype)
                        media_config[name]["block_sizes"] = [block_sizes]
                else:
                    if use_points and "points" not in media:

                        if "points" not in media:
                            """
                            import sys
                            sys.path.append("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA/external/vggt")
                            from vggt.models.vggt import VGGT
                            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
                            from vggt.utils.load_fn import load_and_preprocess_images
                            from vggt.utils.geometry import unproject_depth_map_to_point_map
                            import cv2
                            import numpy as np
                            from llava.mm_utils import dynamic_process_xyzs, process_xyzs

                            vggt_images = load_and_preprocess_images(media["image"], resize_to=518).to(self.vision_tower.device)
                            total_num_frames, _, new_H, new_W = vggt_images.shape
                            with torch.no_grad():
                                with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                                    predictions = self.vggt_model(vggt_images)
                            extrinsics, intrinsics  = pose_encoding_to_extri_intri(predictions["pose_enc"], vggt_images.shape[-2:])
                            world_points = unproject_depth_map_to_point_map(predictions["depth"][0], extrinsics[0], intrinsics[0])

                            # resize the world points to the original image size
                            resized_world_points = []
                            for i in range(len(media["image"])):
                                og_image_width, og_image_height = media["image"][i].size
                                resized_world_points.append(cv2.resize(world_points[i], (og_image_width, og_image_height), interpolation=cv2.INTER_NEAREST))

                            if self.config.normalize_points:
                                resized_world_points = normalize_list_of_coords(resized_world_points)

                            self.config.image_processor = self.vision_tower.image_processor
                            processed_xyzs = process_xyzs(resized_world_points, self.config.image_processor, self.config).to(dtype)
                            media["points"] = [point for point in processed_xyzs]
                            print("using vggt points!")
                            """
                            import sys
                            sys.path.append("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA")
                            from external.Pi3.pi3.utils.basic import load_images_as_tensor_from_list
                            from tools.pi3.utils import align_to_first_view
                            # from llava.mm_utils import dynamic_process_xyzs, process_xyzs

                            pi3_images = load_images_as_tensor_from_list(media["image"]).to(self.vision_tower.device)
                            with torch.no_grad():
                                with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                                    res = self.pi3_model(pi3_images[None]) # Add batch dimension

                            points = res["points"][0].cpu().numpy()
                            cameras = res["camera_poses"][0].cpu().numpy()

                            points, cameras = align_to_first_view(points, cameras)
                            points = normalize_list_of_coords(points)

                            self.config.image_processor = self.vision_tower.image_processor
                            processed_xyzs = process_xyzs(points, self.config.image_processor, self.config).to(dtype)
                            media["points"] = [point for point in processed_xyzs]
                            print("using pi3 points!")

                    # if len(media["image"]) > 1:
                    #     print("Warning: multi-image is not supported for cot for now, set streaming_cot to False")
                    #     streaming_cot = False
                    image_hw_list = [(image.height, image.width) for image in media["image"]]
                    images = process_images(media["image"], self.vision_tower.image_processor, self.config).to(dtype)
                    block_lengths = [1] * images.size(0)
                    streaming_cot = False
                media[name] = [image for image in images]
                media_config[name]["block_lengths"] = block_lengths
                media_config[name]["spatial_feature_block_lengths"] = block_lengths

                # import re
                # def replace_last_image(conversation, num_depths):
                #     extra_depths = "<depth>\n" * num_depths
                #     text = conversation[0]["value"]

                #     # Try with "<image>\n"
                #     new_text, n = re.subn(r'(?s)(.*)(<image>\n)', r'\1\2' + extra_depths, text, count=1)
                #     if n == 0:
                #         # Fallback: "<image>" without newline
                #         new_text, _ = re.subn(r'(?s)(.*)(<image>)', r'\1\2\n' + extra_depths, text, count=1)

                #     conversation[0]["value"] = new_text
                #     return conversation
                # if use_depth:
                #     conversation = replace_last_image(conversation, len(media["depth"]))
                #     print(conversation[0]["value"])

            elif name == "depth":
                self.config.image_processor = self.vision_tower.image_processor
                if self.config.use_fixed_pinhole:
                    print("Using fixed pinhole for depth")
                xyzs = [process_depth(depth, use_fixed_pinhole=self.config.use_fixed_pinhole) for depth in media["depth"]]
                if len(media["depth"]) == 1 and self.config.image_aspect_ratio in ["dynamic", "dynamic_s2"]:
                    if self.config.image_aspect_ratio == "dynamic":
                        processed_xyzs = dynamic_process_xyzs(xyzs, self.config)  # processed_xyzs = (x,448,448,3)
                    else:
                        raise NotImplementedError(f"dynamic_s2 not yet supported")
                else:
                    processed_xyzs = process_xyzs(xyzs, self.vision_tower.image_processor, self.config)
                media["points"] = [xyz.cuda().to(dtype) for xyz in processed_xyzs]
                media.pop("depth")

            elif name == "mask":
                if self.config.image_aspect_ratio == "dynamic_s2":
                    raise NotImplementedError("Dynamic S2 is not supported for mask")
                elif self.config.image_aspect_ratio == "dynamic":
                    processed_masks = dynamic_process_masks(media["mask"], image_hw_list[0], self.config)
                else:
                    processed_masks = process_masks(media["mask"], image_hw_list[0], self.vision_tower.image_processor, self.config)
                media[name] = [_mask.to(dtype).cuda() for _mask in processed_masks]
            elif name == "video":
                if self.config.image_aspect_ratio == "dynamic" and self.config.video_max_tiles > 1:
                    media[name] = [
                        process_images(
                            images,
                            self.vision_tower.image_processor,
                            self.config,
                            enable_dynamic_res=True,
                            max_tiles=self.config.video_max_tiles,
                        ).to(dtype)
                        for images in media[name]
                    ]
                elif self.config.image_aspect_ratio == "dynamic_s2" and self.config.video_max_tiles > 1:
                    self.config.image_processor = self.vision_tower.image_processor
                    if type(self.config.s2_scales) is str:
                        self.config.s2_scales = list(map(int, self.config.s2_scales.split(",")))
                    media[name] = [
                        torch.cat(
                            [
                                process_image(
                                    image,
                                    self.config,
                                    None,
                                    enable_dynamic_s2=True,
                                    max_tiles=self.config.video_max_tiles,
                                )[0].to(dtype)
                                for image in images
                            ]
                        )
                        for images in media[name]
                    ]
                else:
                    if use_points and "points" not in media:
                        import sys
                        sys.path.append("/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA")
                        from external.Pi3.pi3.utils.basic import load_images_as_tensor_from_list
                        from tools.pi3.utils import align_to_first_view
                        # from llava.mm_utils import dynamic_process_xyzs, process_xyzs

                        pi3_images = load_images_as_tensor_from_list(media["video"][0]).to(self.vision_tower.device)
                        with torch.no_grad():
                            with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                                res = self.pi3_model(pi3_images[None]) # Add batch dimension

                        points = res["points"][0].cpu().numpy()
                        cameras = res["camera_poses"][0].cpu().numpy()

                        points, cameras = align_to_first_view(points, cameras)
                        points = normalize_list_of_coords(points)

                        self.config.image_processor = self.vision_tower.image_processor
                        processed_xyzs = process_xyzs(points, self.config.image_processor, self.config).to(dtype)
                        media["points"] = [point for point in processed_xyzs]
                        print("using pi3 points!")

                    conversation[0]["value"] = conversation[0]["value"].replace("<vila/video>", "")
                    images = process_images(media["video"][0], self.vision_tower.image_processor, self.config).to(dtype)
                    block_lengths = [1] * images.size(0)
                    media["image"] = [image for image in images]
                    media_config["image"]["block_lengths"] = block_lengths
                    media_config["image"]["spatial_feature_block_lengths"] = block_lengths
            else:
                raise ValueError(f"Unsupported media type: {name}")

        # if use_depth:
        #     depth_str = "<depth>\n" * len(media["depth"])
        #     new_conv = conversation[0]["value"].rsplit(f"{DEFAULT_IMAGE_TOKEN}", 1)
        #     new_conv = f"{DEFAULT_IMAGE_TOKEN}\n{depth_str}".join(new_conv)
        #     conversation[0]["value"] = new_conv
        #     print(conversation[0]["value"])

        # Add placeholder for mask
        if "mask" not in media and "image" in media:
            media["mask"] = [None] * len(media["image"])

        # Add placeholder for vggt_feature
        if "vggt_feature" not in media and "image" in media:
            media["vggt_feature"] = [True] * len(media["image"])

        # Tokenize the conversation
        input_ids = (
            tokenize_conversation(
                conversation,
                self.tokenizer,
                mm_use_bos_eos_tokens=self.config.mm_use_bos_eos_tokens,
                unified_audio_encoder=self.config.unified_audio_encoder,
                add_generation_prompt=True,
            )
            .cuda()
            .unsqueeze(0)
        )

        # Set up the generation config
        generation_config = generation_config or self.default_generation_config

        if streaming_cot:
            max_new_tokens = 1024
            output_ids = []
            for i in range(max_new_tokens):

                # situation one: first token --> do prefill
                # situation two: not first token, but is normal text --> embed the new token and cat with previous embeds
                # situation three: not first token, but is <end_of_box> --> need to look back box start and extract region embeddings and append to next token
                if i == 0:
                    step_embeds, _, attention_mask, _ = self._embed(input_ids, media, media_config, None, None)
                    past = None
                    cache_pos = None
                    output_str = ""
                else:
                    if yield_str == "</box>":
                        time_start = time.time()
                        pattern_box   = r"<box>\*\*(Image-\d+)\*\*\[(.*?)\]</box>"  # [x1,y1,x2,y2]
                        pattern_point = r"<box>\*\*(Image-\d+)\*\*\((.*?)\)</box>"  # (x,y)
                        # pattern_box   = r"\[\s*([\d.\s,]+)\s*\]"   # captures x1,y1,x2,y2
                        # pattern_point = r"\(\s*([\d.\s,]+)\s*\)"   # captures x,y

                        image_tag = "Image-1"
                        box = None

                        try:
                            # 1) Try full box [x1,y1,x2,y2]
                            matches = re.findall(pattern_box, output_str)
                            if matches:
                                image_tag, coords = matches[-1]
                                nums = list(map(float, coords.split(",")))
                                if len(nums) == 4:
                                    box = nums
                                else:
                                    raise ValueError("Expected 4 numbers in [] form.")

                            # 2) If not found, try point (x,y) and expand to a tiny box
                            if box is None:
                                matches = re.findall(pattern_point, output_str)
                                if matches:
                                    image_tag, coords = matches[-1]
                                    nums = list(map(float, coords.split(",")))
                                    if len(nums) == 2:
                                        x, y = nums
                                        eps = 0.02  # adjust if you want a larger/smaller box
                                        x1 = max(0.0, x - eps); y1 = max(0.0, y - eps)
                                        x2 = min(1.0, x + eps); y2 = min(1.0, y + eps)
                                        box = [x1, y1, x2, y2]
                                    else:
                                        raise ValueError("Expected 2 numbers in () form.")

                            # 3) If still nothing, default to whole image
                            if box is None:
                                print("Failed to parse box/point, using whole image as backup.")
                                box = [0.0, 0.0, 1.0, 1.0]

                        except Exception as e:
                            print(f"Failed to parse region: {e}. Using whole image as backup.")
                            box = [0.0, 0.0, 1.0, 1.0]

                        # Extract numeric index from 'Image-#'
                        m = re.search(r"(\d+)", image_tag)
                        img_idx = int(m.group(1)) - 1 if m else 0
                        
                        if img_idx >= len(image_hw_list):
                            img_idx = 0
                            print(f"Image index {img_idx} is out of range, using first image as backup.")
                        target_image_hw = image_hw_list[img_idx]
                        region = [[box[0] * target_image_hw[1], box[1] * target_image_hw[0], box[2] * target_image_hw[1], box[3] * target_image_hw[0], target_image_hw[0], target_image_hw[1]]]
                        denormalized_box = [Mask("bbox", region)]

                        post_media = {}
                        post_media_config = defaultdict(dict)
                        
                        if self.config.image_aspect_ratio == "dynamic_s2":
                            raise NotImplementedError("Dynamic S2 is not supported for mask")
                        elif self.config.image_aspect_ratio == "dynamic":
                            processed_masks = dynamic_process_masks(denormalized_box, None, self.config)
                        else:
                            processed_masks = process_masks(denormalized_box, None, self.vision_tower.image_processor, self.config)
                        post_media["mask"] = [_mask.to(dtype).cuda() for _mask in processed_masks]
                        

                        post_media["image"] = media["image"]
                        post_media["points"] = media["points"]
                        post_media_config["image"]["block_lengths"] = media_config["image"]["block_lengths"]
                        post_media_config["image"]["spatial_feature_block_lengths"] = media_config["image"]["spatial_feature_block_lengths"]

                        query_mask_ids = torch.tensor([self.tokenizer.media_token_ids["mask"],self.tokenizer.mask_end_id]).to(step_embeds.device)[None]
                        mask_embeds, _, _, _ = self._embed(query_mask_ids, post_media, post_media_config, None, None, ignore_consumed_warning=True)
                        # inputs_embeds = torch.cat([inputs_embeds, mask_embeds], dim=1)
                        output_str = output_str + "<mask></mask>"
                        step_embeds = mask_embeds
                        print(f"Time taken to process mask and embed: {time.time() - time_start} seconds")

                    else:
                        step_embeds = self.llm.model.embed_tokens(next_id).to(step_embeds.device)
                        # inputs_embeds = torch.cat([inputs_embeds, new_embed], dim=1)

                # llm_out = self.llm(inputs_embeds=inputs_embeds, output_hidden_states=False, use_cache=True)
                # step_embeds = inputs_embeds if past is None else inputs_embeds[:, -1:, :]
                llm_out = self.llm(inputs_embeds=step_embeds, output_hidden_states=False, use_cache=True, past_key_values=past, cache_position=cache_pos)

                past = llm_out.past_key_values
                cache_pos = getattr(llm_out, "cache_position", None)

                next_id = llm_out.logits[:, -1, :].argmax(-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_id], dim=-1)

                yield_str = self.tokenizer.decode(next_id[0], skip_special_tokens=False)

                if yield_str == "<|im_end|>":
                    break

                # last_token_logits = prefill_output.logits[:, -1, :]
                # token = int(torch.argmax(last_token_logits))
                # output_ids.append(token)

                # output_str = self.tokenizer.decode(output_ids, skip_special_tokens=False, spaces_between_special_tokens=False, )
                # new_chr = self.tokenizer.decode([token], skip_special_tokens=False, spaces_between_special_tokens=False, )
                output_str = output_str + yield_str
                # print(output_str)

            # find the content inside <answer> </answer>
            # answer_content = re.search(r"<answer>\n(.*?)\n</answer>", output_str)
            # if answer_content:
            #     print(output_str)
            #     response = answer_content.group(1)
            #     if cot_return_full_output:
            #         return response, output_str
            #     return response
            print(output_str)

            # 1) Strict match: <answer>\n ... \n</answer>
            m = re.search(r"<answer>\n(.*?)\n</answer>", output_str, flags=re.DOTALL)
            if m:
                response = m.group(1).strip()
                response = response.replace("\n", "").replace("<answer>", "").replace("</answer>", "").strip()
                if cot_return_full_output:
                    return response, output_str
                return response

            # 2) Flexible match: <answer> ... </answer> (allow no newlines)
            m = re.search(r"<answer>\s*(.*?)\s*</answer>", output_str, flags=re.DOTALL)
            if m:
                response = m.group(1).strip()
                response = response.replace("\n", "").replace("<answer>", "").replace("</answer>", "").strip()
                if cot_return_full_output:
                    return response, output_str
                return response

            # 3) Fallback: take everything after the last </think>
            think_end = output_str.rfind("</think>")
            if think_end != -1:
                response = output_str[think_end + len("</think>"):].strip()
                response = response.replace("\n", "").replace("<answer>", "").replace("</answer>", "").strip()
                if cot_return_full_output:
                    return response, output_str
                return response

            # 4) Nothing found
            if cot_return_full_output:
                return "", output_str

        # Generate the response
        try:
            output_ids = self.generate(
                input_ids=input_ids,
                media=media,
                media_config=media_config,
                generation_config=generation_config,
                logits_processor=xgr_logits_processor,  # structured generation
            )
        except ValueError:
            if not generation_config.do_sample:
                raise
            # FIXME(zhijianl): This is a temporary workaround for the sampling issue
            logging.warning("Generation failed with sampling, retrying with greedy decoding.")
            generation_config.do_sample = False
            output_ids = self.generate(
                input_ids=input_ids,
                media=media,
                media_config=media_config,
                generation_config=generation_config,
                logits_processor=xgr_logits_processor,
            )

        if return_image_hidden:
            inputs_embeds, labels, attention_mask, vggt_masks = self._embed(input_ids, media, media_config, None, None)
            prefill_output = self.llm(inputs_embeds=inputs_embeds, output_hidden_states=True)
            last_hidden_states = prefill_output.hidden_states[-1]
            _, _, llm_hidden_dim = last_hidden_states.shape
            image_features = last_hidden_states[vggt_masks.bool()].view(-1, 122, llm_hidden_dim)
            image_features = image_features[:, :-1, :] # ignore last dim of 122, it is \n token

            if self.get_vggt_decoder().vggt_decoder_type == "perceiver3":
                feature_chunks = torch.split(image_features, media_config["image"]["spatial_feature_block_lengths"], dim=0)
                max_len = 13
                padded_chunks = [
                    torch.cat([
                        chunk,
                        torch.zeros(max_len - chunk.shape[0], *chunk.shape[1:], dtype=chunk.dtype, device=chunk.device)
                    ], dim=0)
                    for chunk in feature_chunks
                ]
                padded_chunks = [chunk.view(1, -1, llm_hidden_dim) for chunk in padded_chunks]
                padded_chunks = torch.cat(padded_chunks, dim=0)
                image_features_proj = self.get_vggt_decoder()(padded_chunks)

            elif self.get_vggt_decoder().vggt_decoder_type == "linear5":
                point_features_proj, camera_features_proj = self.get_vggt_decoder()(image_features)

        # Decode the response
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        if return_image_hidden:
            if self.get_vggt_decoder().vggt_decoder_type == "linear5":
                return response, point_features_proj, camera_features_proj
            return response, image_features_proj
        else:
            return response

    @property
    def default_generation_config(self) -> GenerationConfig:
        generation_config = copy.deepcopy(self.generation_config or GenerationConfig())
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must have an EOS token")
        if generation_config.max_length == GenerationConfig().max_length:
            generation_config.max_length = self.tokenizer.model_max_length
        if generation_config.pad_token_id is None:
            generation_config.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        if generation_config.bos_token_id is None:
            generation_config.bos_token_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
        if generation_config.eos_token_id is None:
            generation_config.eos_token_id = self.tokenizer.stop_token_ids
        return generation_config


class LlavaTopDownMetaForCausalLM(LlavaMetaForCausalLM):
    def encode_images_ps3(
        self,
        images,
        image_num_each_sample=None,
        top_down_prompts=None,
        concat_low_high_res_features=False,
        smooth_selection_prob=False,
        num_look_close=None,
        gt_selection_maps=None,
        original_image_sizes=None,
    ):

        if original_image_sizes is not None and getattr(self.config, "ps3_dynamic_aspect_ratio", False):
            assert len(images) == len(original_image_sizes)
            thresholds = [
                (
                    self.get_vision_tower().vision_tower.vision_model.ps3_scales[i]
                    + self.get_vision_tower().vision_tower.vision_model.ps3_scales[i + 1]
                )
                / 2
                for i in range(1, len(self.get_vision_tower().vision_tower.vision_model.ps3_scales) - 1)
            ]
            only_select_first_n_scale = []
            for i, (img, original_size) in enumerate(zip(images, original_image_sizes)):
                if (
                    max(original_size) > thresholds[-1]
                    or self.get_vision_tower().vision_tower.vision_model.ps3_scales[-1] <= 2000
                ):
                    only_select_first_n_scale.append(len(thresholds) + 1)
                else:
                    only_select_first_n_scale.append(len(thresholds))
        else:
            only_select_first_n_scale = None

        if only_select_first_n_scale is not None and num_look_close != 0:
            # if only_select_first_n_scale is not None, then we split the input into different groups, where each group has the same only_select_first_n_scale
            # Currently we only expect 1 or 2 groups, corresponding only_select_first_n_scale = 2 (756 + 1512) or 3 (756 + 1512 + 3780).
            # If there is only 1 group, then we add a dummy input as the second group.
            # The purpose is to make sure every rank processes 2 groups, so that the number of times forward() is called is the same across different ranks. Otherwise zero3 will hang.
            assert all([x == 2 or x == 3 for x in only_select_first_n_scale])
            x_masks_each_group = [
                [x == 2 for x in only_select_first_n_scale],
                [x == 3 for x in only_select_first_n_scale],
            ]
            image_features_each_group = []
            selection_maps_each_group = []
            select_probs_each_group = []
            for x_mask in x_masks_each_group:
                if sum(x_mask) == 0:
                    x_mask = deepcopy(x_mask)
                    x_mask[0] = True
                if num_look_close is not None:
                    image_features, selection_maps, select_probs = self.get_vision_tower()(
                        images[x_mask],
                        top_down_prompts[x_mask] if top_down_prompts is not None else None,
                        num_look_close,
                        None,
                        smooth_selection_prob,
                        gt_selection_maps[x_mask] if gt_selection_maps is not None else None,
                        [only_select_first_n_scale[i] for i, m in enumerate(x_mask) if m],
                    )
                elif self.num_token_look_close is not None:
                    image_features, selection_maps, select_probs = self.get_vision_tower()(
                        images[x_mask],
                        top_down_prompts[x_mask] if top_down_prompts is not None else None,
                        None,
                        self.num_token_look_close,
                        smooth_selection_prob,
                        gt_selection_maps[x_mask] if gt_selection_maps is not None else None,
                        [only_select_first_n_scale[i] for i, m in enumerate(x_mask) if m],
                    )
                else:
                    image_features, selection_maps, select_probs = self.get_vision_tower()(
                        images[x_mask],
                        top_down_prompts[x_mask] if top_down_prompts is not None else None,
                        self.num_look_close,
                        None,
                        smooth_selection_prob,
                        gt_selection_maps[x_mask] if gt_selection_maps is not None else None,
                        [only_select_first_n_scale[i] for i, m in enumerate(x_mask) if m],
                    )
                image_features_each_group.append(image_features)
                selection_maps_each_group.append(selection_maps)
                select_probs_each_group.append(select_probs)

            image_features = torch.zeros(
                images.shape[0],
                *image_features_each_group[0].shape[1:],
                device=image_features_each_group[0].device,
                dtype=image_features_each_group[0].dtype,
            )
            selection_maps = [
                torch.zeros(
                    images.shape[0],
                    *selection_maps_each_group[0][i].shape[1:],
                    device=selection_maps_each_group[0][i].device,
                    dtype=selection_maps_each_group[0][i].dtype,
                )
                for i in range(len(selection_maps_each_group[0]))
            ]
            select_probs = [
                torch.zeros(
                    images.shape[0],
                    *select_probs_each_group[0][i].shape[1:],
                    device=select_probs_each_group[0][i].device,
                    dtype=select_probs_each_group[0][i].dtype,
                )
                for i in range(len(select_probs_each_group[0]))
            ]

            for i, x_mask in enumerate(x_masks_each_group):
                if sum(x_mask) == 0:
                    image_features += image_features_each_group[i].sum() * 0
                    for j in range(len(selection_maps)):
                        select_probs[j] += select_probs_each_group[i][j].sum() * 0
                else:
                    image_features[x_mask] = image_features_each_group[i]
                    for j in range(len(selection_maps)):
                        selection_maps[j][x_mask] = selection_maps_each_group[i][j]
                        select_probs[j][x_mask] = select_probs_each_group[i][j]
        else:
            if num_look_close is not None:
                image_features, selection_maps, select_probs = self.get_vision_tower()(
                    images,
                    top_down_prompts,
                    num_look_close,
                    None,
                    smooth_selection_prob,
                    gt_selection_maps,
                    only_select_first_n_scale,
                )
            elif self.num_token_look_close is not None:
                image_features, selection_maps, select_probs = self.get_vision_tower()(
                    images,
                    top_down_prompts,
                    None,
                    self.num_token_look_close,
                    smooth_selection_prob,
                    gt_selection_maps,
                    only_select_first_n_scale,
                )
            else:
                image_features, selection_maps, select_probs = self.get_vision_tower()(
                    images,
                    top_down_prompts,
                    self.num_look_close,
                    None,
                    smooth_selection_prob,
                    gt_selection_maps,
                    only_select_first_n_scale,
                )

        # Each image has different size when we choose to process on the original aspect ratio. Complete each selection map to be square
        # selection_maps: list of selection maps, each element in the list is a list of maps at different scales. Each map is 1 * H * W
        if type(image_features) is list:
            image_features = [x.squeeze(0) for x in image_features]
            padded_selection_maps = []
            for smaps in selection_maps:
                size_each_scale = [smap.shape[-2:] for smap in smaps]
                new_size_each_scale = [(max(size[0], size[1]), max(size[0], size[1])) for size in size_each_scale]
                smaps = [
                    F.pad(smap, (0, new_size[1] - size[1], 0, new_size[0] - size[0]))
                    for smap, new_size, size in zip(smaps, new_size_each_scale, size_each_scale)
                ]
                padded_selection_maps.append(smaps)
            selection_maps = [
                torch.cat([smaps[i] for smaps in padded_selection_maps], dim=0)
                for i in range(len(padded_selection_maps[0]))
            ]

        if "mlp_downsample" in self.mm_projector.config.mm_projector_type:
            if (
                self.mm_projector.config.mm_projector_type == "mlp_downsample"
                or self.mm_projector.config.mm_projector_type == "mlp_downsample_2x2_fix"
            ):
                downsample_ratio = 2
            elif (
                self.mm_projector.config.mm_projector_type == "mlp_downsample_3x3"
                or self.mm_projector.config.mm_projector_type == "mlp_downsample_3x3_fix"
            ):
                downsample_ratio = 3

            # pass low-res tokens to mm_projector
            low_res_token_num = self.get_vision_tower().vision_tower.vision_model.low_res_token_num
            low_res_image_features = torch.stack([x[:low_res_token_num] for x in image_features], dim=0)
            low_res_image_features = self.get_mm_projector()(low_res_image_features)

            # add pos embed and scale embed to low-res tokens
            if self.use_high_res_pos_embed:
                pe = rearrange(
                    self.get_mm_projector().high_res_pos_embed,
                    "b (h w) c -> b c h w",
                    h=int(self.get_mm_projector().high_res_pos_embed.shape[1] ** 0.5),
                )
                pe = F.interpolate(pe, int(low_res_image_features.shape[1] ** 0.5), mode="area")
                pe = rearrange(pe, "b c h w -> b (h w) c")
                low_res_image_features = low_res_image_features + pe + self.get_mm_projector().high_res_scale_embed[0]

            if num_look_close == 0:
                return low_res_image_features, selection_maps, select_probs

            # For high-res tokens, since they are not the full image, if the mm_project is mlp_downsample then it's probalematic to reshape and downsample it.
            B, C = len(image_features), image_features[0].shape[-1]
            selection_maps_concat = torch.cat([m.flatten(1, 2) for m in selection_maps], dim=1)
            high_res_feature = torch.zeros(
                B, selection_maps_concat.shape[1], C, device=image_features[0].device, dtype=image_features[0].dtype
            )
            for id in range(B):
                high_res_feature[id][selection_maps_concat[id].bool()] = image_features[id][low_res_token_num:]

            prev_num_token = 0
            processed_high_res_features = []
            for scale_id in range(len(selection_maps)):
                cur_feature = high_res_feature[
                    :,
                    prev_num_token : prev_num_token
                    + selection_maps[scale_id].shape[1] * selection_maps[scale_id].shape[2],
                ]
                cur_feature = self.get_mm_projector()(cur_feature, feature_size=selection_maps[scale_id].shape[-2:])
                processed_high_res_features.append(cur_feature)
                prev_num_token += selection_maps[scale_id].shape[1] * selection_maps[scale_id].shape[2]
            processed_high_res_features = torch.cat(processed_high_res_features, dim=1)

            # add pos embed and scale embed to high-res tokens
            if self.use_high_res_pos_embed:
                pe = rearrange(
                    self.get_mm_projector().high_res_pos_embed,
                    "b (h w) c -> b c h w",
                    h=int(self.get_mm_projector().high_res_pos_embed.shape[1] ** 0.5),
                )
                pe_each_scale = [
                    F.interpolate(
                        pe,
                        (ceil(smap.shape[-2] / downsample_ratio), ceil(smap.shape[-1] / downsample_ratio)),
                        mode="area",
                    )
                    for smap in selection_maps
                ]
                pe_each_scale = [rearrange(pe, "b c h w -> b (h w) c") for pe in pe_each_scale]
                pe_each_scale = [
                    pe + self.get_mm_projector().high_res_scale_embed[i + 1] for i, pe in enumerate(pe_each_scale)
                ]
                high_res_pos_emb_flatten = torch.cat(pe_each_scale, dim=1)
                processed_high_res_features = processed_high_res_features + high_res_pos_emb_flatten

            downsampled_selection_maps = [
                F.interpolate(
                    m.unsqueeze(1),
                    (ceil(m.shape[-2] / downsample_ratio), ceil(m.shape[-1] / downsample_ratio)),
                    mode="area",
                )
                .squeeze(1)
                .flatten(1, 2)
                for m in selection_maps
            ]
            downsampled_selection_maps_concat = torch.cat(downsampled_selection_maps, dim=1)
            processed_high_res_features = [
                x[m == 1] for x, m in zip(processed_high_res_features, downsampled_selection_maps_concat)
            ]  # only keep the downsampled high-res token where all 2x2 original high-res tokens are selected

            processed_high_res_features = [
                x if x.shape[0] != 0 else low_res_image_features[i, :1]
                for i, x in enumerate(processed_high_res_features)
            ]  # in case no 2x2 original high-res tokens are selected

            # If look_close = 0, then throw away all high-res features
            if num_look_close == 0 or (num_look_close is None and self.num_look_close == 0):
                processed_high_res_features = [
                    low_res_image_features[i, :1] for i in range(len(processed_high_res_features))
                ]

            # aggregate low-res and high-res features
            if concat_low_high_res_features:
                image_features = [
                    torch.cat([low_res_x, high_res_x], dim=0)
                    for low_res_x, high_res_x in zip(low_res_image_features, processed_high_res_features)
                ]
            else:
                if sum(image_num_each_sample) == 0:
                    image_features = [low_res_image_features[0][:1] + processed_high_res_features[0][:1]]
                    return image_features, selection_maps, select_probs
                assert len(low_res_image_features) == sum(image_num_each_sample) and len(
                    processed_high_res_features
                ) == sum(image_num_each_sample)
                image_features = []
                cnt = 0
                for num in image_num_each_sample:
                    image_features.extend([low_res_image_features[i] for i in range(cnt, cnt + num)])
                    image_features.extend([processed_high_res_features[i] for i in range(cnt, cnt + num)])
                    cnt += num

        else:
            assert type(image_features) is not list
            B = image_features.shape[0]
            low_res_token_num = self.get_vision_tower().vision_tower.vision_model.low_res_token_num
            low_res_image_features = image_features[:, :low_res_token_num]
            high_res_image_features = image_features[:, low_res_token_num:]
            low_res_image_features = self.get_mm_projector()(low_res_image_features)
            high_res_image_features = self.get_mm_projector()(high_res_image_features)

            # add pos embed and scale embed to low-res tokens
            if self.use_high_res_pos_embed:
                low_res_image_features = (
                    low_res_image_features
                    + self.get_mm_projector().high_res_pos_embed
                    + self.get_mm_projector().high_res_scale_embed[0]
                )

            if num_look_close == 0:
                return low_res_image_features, selection_maps, select_probs

            # add pos embed and scale embed to high-res tokens
            if self.use_high_res_pos_embed:
                pe = rearrange(
                    self.get_mm_projector().high_res_pos_embed,
                    "b (h w) c -> b c h w",
                    h=int(self.get_mm_projector().high_res_pos_embed.shape[1] ** 0.5),
                )
                pe_each_scale = [F.interpolate(pe, smap.shape[-2:], mode="area") for smap in selection_maps]
                pe_each_scale = [rearrange(pe, "b c h w -> b (h w) c") for pe in pe_each_scale]
                pe_each_scale = [
                    pe + self.get_mm_projector().high_res_scale_embed[i + 1] for i, pe in enumerate(pe_each_scale)
                ]
                high_res_pos_emb_flatten = torch.cat(pe_each_scale, dim=1)
                selection_maps_flatten = torch.cat([m.flatten(1, 2) for m in selection_maps], dim=1)
                high_res_pos_emb_selected = high_res_pos_emb_flatten[selection_maps_flatten == 1].reshape(
                    B, -1, high_res_pos_emb_flatten.shape[-1]
                )
                high_res_image_features = [
                    x + high_res_pos_emb_selected[i] for i, x in enumerate(high_res_image_features)
                ]

            # If look_close = 0, then throw away all high-res features
            if num_look_close == 0 or (num_look_close is None and self.num_look_close == 0):
                high_res_image_features = [low_res_image_features[i, :1] for i in range(len(high_res_image_features))]

            # aggregate low-res and high-res features
            if concat_low_high_res_features:
                image_features = [
                    torch.cat([low_res_x, high_res_x], dim=0)
                    for low_res_x, high_res_x in zip(low_res_image_features, processed_high_res_features)
                ]
            else:
                if sum(image_num_each_sample) == 0:
                    image_features = [low_res_image_features[0][:1] + high_res_image_features[0][:1]]
                    return image_features, selection_maps, select_probs
                assert len(low_res_image_features) == sum(image_num_each_sample) and len(
                    high_res_image_features
                ) == sum(image_num_each_sample)
                image_features = []
                cnt = 0
                for num in image_num_each_sample:
                    image_features.extend([low_res_image_features[i] for i in range(cnt, cnt + num)])
                    image_features.extend([high_res_image_features[i] for i in range(cnt, cnt + num)])
                    cnt += num

        return image_features, selection_maps, select_probs

    def _embed(
        self,
        input_ids: torch.Tensor,
        media: Dict[str, List[torch.Tensor]],
        media_config: Dict[str, Dict[str, Any]],
        labels: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        top_down_prompts=None,
        instance_id_with_image=None,
        smooth_selection_prob=False,
        num_look_close=None,
        gt_selection_maps=None,
        original_image_sizes=None,
        ignore_consumed_warning=False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        labels = labels if labels is not None else torch.full_like(input_ids, IGNORE_INDEX)
        attention_mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)

        IMAGE_TOKEN_INDEX = self.tokenizer.media_token_ids["image"]
        num_images_each_instance = (input_ids == IMAGE_TOKEN_INDEX).sum(dim=-1)[instance_id_with_image]

        # Extract text embeddings
        text_embeds = self.llm.model.embed_tokens(input_ids)

        # Extract media embeddings
        if top_down_prompts is not None:
            if num_images_each_instance.sum() > 0:
                top_down_prompts = top_down_prompts.repeat_interleave(
                    num_images_each_instance, dim=0
                )  # For sample with multiple images, copy the prompt so that each image has a copy of the prompt
                assert (
                    len(media["image"]) == top_down_prompts.shape[0]
                ), f"{len(media['image'])} != {top_down_prompts.shape[0]}, num_images_each_instance: {num_images_each_instance}, instance_id_with_image: {instance_id_with_image}"
        media_embeds, top_down_selection_maps, top_down_selection_probs = self.__embed_media_tokens(
            media,
            media_config,
            num_images_each_instance,
            top_down_prompts,
            True,
            smooth_selection_prob,
            num_look_close,
            gt_selection_maps,
            original_image_sizes,
        )

        # This is a workaround to make sure the dummy embeddings are consumed
        while media_embeds.get("dummy"):
            dummy_embed = media_embeds["dummy"].popleft()
            text_embeds += torch.sum(dummy_embed) * 0

        # Remove padding
        batch_size = labels.shape[0]
        text_embeds = [text_embeds[k][attention_mask[k]] for k in range(batch_size)]
        labels = [labels[k][attention_mask[k]] for k in range(batch_size)]

        # Build inverse mapping from token ID to media name
        media_tokens = {}
        for name, token_id in self.tokenizer.media_token_ids.items():
            media_tokens[token_id] = name

        # Fuse text and media embeddings
        inputs_m, labels_m = [], []
        for k in range(batch_size):
            inputs_mk, labels_mk = [], []
            pos = 0
            while pos < len(labels[k]):
                if input_ids[k][pos].item() in media_tokens:
                    end = pos + 1
                    name = media_tokens[input_ids[k][pos].item()]
                    input = media_embeds[name].popleft()
                    label = torch.full([input.shape[0]], IGNORE_INDEX, device=labels[k].device, dtype=labels[k].dtype)
                else:
                    end = pos
                    while end < len(labels[k]) and input_ids[k][end].item() not in media_tokens:
                        end += 1
                    input = text_embeds[k][pos:end]
                    label = labels[k][pos:end]
                inputs_mk.append(input)
                labels_mk.append(label)
                pos = end
            inputs_m.append(torch.cat(inputs_mk, dim=0))
            labels_m.append(torch.cat(labels_mk, dim=0))
        inputs, labels = inputs_m, labels_m

        # Check if all media embeddings are consumed
        for name in media_embeds:
            if media_embeds[name] and not ignore_consumed_warning:
                raise ValueError(f"Not all {name} embeddings are consumed!")

        # Truncate sequences to `model_max_length` as media embeddings are inserted
        inputs, labels = self._LlavaMetaForCausalLM__truncate_sequence(inputs, labels)

        # Pad sequences to the longest one in the batch
        return (
            *self._LlavaMetaForCausalLM__batchify_sequence(inputs, labels),
            top_down_selection_maps,
            top_down_selection_probs,
        )

    def __embed_media_tokens(
        self,
        media: Dict[str, List[torch.Tensor]],
        media_config: Dict[str, Dict[str, Any]],
        image_num_each_sample=None,
        top_down_prompts=None,
        concat_low_high_res_features=False,
        smooth_selection_prob=False,
        num_look_close=None,
        gt_selection_maps=None,
        original_image_sizes=None,
    ) -> Dict[str, List[torch.Tensor]]:
        embeds = defaultdict(deque)
        for name in media:
            if self.training:
                # Gather metainfo of media objects from all ranks
                info = [{"shape": tensor.shape, "dtype": tensor.dtype} for tensor in media.get(name, [])]
                infos = list(chain(*distributed.all_gather(info)))

                # The entire batch does not contain any media objects of this type.
                if not infos:
                    if name == "image":
                        top_down_selection_maps = torch.zeros(10, 10, 10, device=self.device)
                        top_down_selection_probs = torch.zeros(10, 10, 10, device=self.device)
                    continue

                # Create a dummy tensor to ensure the encoder is called, otherwise the training will hang.
                if not media.get(name):
                    dummy = torch.zeros(infos[0]["shape"], dtype=infos[0]["dtype"], device=self.device)
                    dummy_embeds, top_down_selection_maps, top_down_selection_probs = self.encoders[name](
                        [dummy],
                        media_config[name],
                        ps3=True,
                        image_num_each_sample=image_num_each_sample,
                        top_down_prompts=top_down_prompts[:1] if top_down_prompts is not None else None,
                        concat_low_high_res_features=concat_low_high_res_features,
                        smooth_selection_prob=smooth_selection_prob,
                        num_look_close=num_look_close,
                        gt_selection_maps=gt_selection_maps,
                        original_image_sizes=[(dummy.shape[-2], dummy.shape[-1])],
                    )
                    embeds["dummy"].extend(dummy_embeds)
                    continue
            if name == "image":
                image_embeds, top_down_selection_maps, top_down_selection_probs = self.encoders[name](
                    media[name],
                    media_config[name],
                    ps3=True,
                    image_num_each_sample=image_num_each_sample,
                    top_down_prompts=top_down_prompts,
                    concat_low_high_res_features=concat_low_high_res_features,
                    smooth_selection_prob=smooth_selection_prob,
                    num_look_close=num_look_close,
                    gt_selection_maps=gt_selection_maps,
                    original_image_sizes=original_image_sizes,
                )
                embeds[name] = deque(image_embeds)
            else:
                embeds[name] = deque(self.encoders[name](media[name], media_config[name]))
        return embeds, top_down_selection_maps, top_down_selection_probs

    def get_user_prompt_end_text(self):
        assert self.tokenizer.chat_template is not None, "chat_template must be provided in the tokenizer."

        dummy_prompt = "Here is the prompt."
        dummy_conv = [{"role": "user", "content": dummy_prompt}]
        text = self.tokenizer.apply_chat_template(dummy_conv, add_generation_prompt=True, tokenize=False)
        user_prompt_end_text = text.split(dummy_prompt)[-1].strip()
        return user_prompt_end_text

    def get_user_prompt_end_id_pos(self, input_ids):
        user_prompt_ending_text = self.get_user_prompt_end_text()

        ending_ids = self.tokenizer(user_prompt_ending_text, return_tensors="pt").input_ids.to(input_ids.device)
        ending_ids_len = ending_ids.shape[1]
        end_pos = torch.ones(input_ids.shape[0], device=input_ids.device, dtype=torch.long) * input_ids.shape[1] - 1
        for i in range(input_ids.shape[1] - ending_ids_len + 1):
            mask = torch.all(input_ids[:, i : i + ending_ids_len] == ending_ids, dim=1)
            if mask.sum() > 0:
                end_pos[mask] = torch.minimum(end_pos[mask], torch.ones_like(end_pos[mask]) * i - 1)
        return end_pos

    @torch.inference_mode()
    def generate_content(
        self,
        prompt: Union[str, List],
        generation_config: Optional[GenerationConfig] = None,
        response_format: Optional[ResponseFormat] = None,
        # PS3 configs
        return_selection_probs: bool = False,
        smooth_selection_prob=False,
        gt_selection_map=None,
        original_image_sizes=None,
    ) -> str:
        # TODO(zhijianl): Support directly taking conversation as input
        conversation = [{"from": "human", "value": prompt}]

        # Convert response format to logits processor
        if response_format:
            xgr_logits_processor = self.get_xgr_logits_processor(response_format)
        else:
            xgr_logits_processor = None

        # Extract media from the conversation

        # TODO (extract and preprocess should be done together, as the preprocess of image and video can be different, i.e. when dynamic res is used)
        media = extract_media(conversation, self.config)

        # Process media
        media_config = defaultdict(dict)
        for name in media:
            if name == "image":
                if len(media["image"]) == 1 and self.config.image_aspect_ratio in ["dynamic", "dynamic_s2"]:
                    self.config.image_processor = self.vision_tower.image_processor
                    if self.config.image_aspect_ratio == "dynamic":
                        images = process_image(media["image"][0], self.config, None, enable_dynamic_res=True).half()
                        conversation[0]["value"] = conversation[0]["value"].replace(
                            DEFAULT_IMAGE_TOKEN, f"{DEFAULT_IMAGE_TOKEN}\n" * images.shape[0]
                        )
                    else:
                        if type(self.config.s2_scales) is str:
                            self.config.s2_scales = list(map(int, self.config.s2_scales.split(",")))
                        images, block_sizes = process_image(
                            media["image"][0], self.config, None, enable_dynamic_s2=True
                        )
                        images = images.half()
                        media_config[name]["block_sizes"] = [block_sizes]
                else:
                    images = process_images(media["image"], self.vision_tower.image_processor, self.config).half()
                media[name] = [image for image in images]
            elif name == "video":
                media[name] = [
                    process_images(images, self.vision_tower.image_processor, self.config).half()
                    for images in media[name]
                ]
            else:
                raise ValueError(f"Unsupported media type: {name}")

        # Tokenize the conversation
        input_ids = (
            tokenize_conversation(
                conversation,
                self.tokenizer,
                mm_use_bos_eos_tokens=self.config.mm_use_bos_eos_tokens,
                unified_audio_encoder=self.config.unified_audio_encoder,
                add_generation_prompt=True,
            )
            .cuda()
            .unsqueeze(0)
        )

        # Set up the generation config
        generation_config = generation_config or self.default_generation_config

        # Generate the response
        try:
            outputs = self.generate(
                input_ids=input_ids,
                media=media,
                media_config=media_config,
                return_selection_probs=return_selection_probs,
                smooth_selection_prob=smooth_selection_prob,
                gt_selection_map=gt_selection_map,
                original_image_sizes=original_image_sizes,
                generation_config=generation_config,
                logits_processor=xgr_logits_processor,  # structured generation
            )
        except ValueError:
            if not generation_config.do_sample:
                raise
            # FIXME(zhijianl): This is a temporary workaround for the sampling issue
            logging.warning("Generation failed with sampling, retrying with greedy decoding.")
            generation_config.do_sample = False
            outputs = self.generate(
                input_ids=input_ids,
                media=media,
                media_config=media_config,
                return_selection_probs=return_selection_probs,
                smooth_selection_prob=smooth_selection_prob,
                gt_selection_map=gt_selection_map,
                original_image_sizes=original_image_sizes,
                generation_config=generation_config,
                logits_processor=xgr_logits_processor,
            )

        if return_selection_probs:
            output_ids, top_down_selection_maps, top_down_selection_probs = outputs
        else:
            output_ids = outputs

        # Decode the response
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        if return_selection_probs:
            return response, top_down_selection_maps, top_down_selection_probs
        else:
            return response

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Optional[torch.FloatTensor] = None,
        media: Optional[Dict[str, List[torch.Tensor]]] = None,
        media_config: Dict[str, Dict[str, Any]] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        # PS3 configs
        return_selection_probs: bool = False,
        smooth_selection_prob=False,
        gt_selection_map=None,
        original_image_sizes=None,
        **generation_kwargs,
    ):
        if media is not None:
            # Get look close positions
            if self.look_close_mode == "after_prompt":
                look_close_positions = self.get_user_prompt_end_id_pos(input_ids)
            elif self.look_close_mode == "after_image":
                # look_close_positions = [(ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0][-1] for ids in input_ids]
                # look_close_positions = torch.LongTensor(look_close_positions).to(input_ids.device)
                look_close_positions = None
            else:
                raise NotImplementedError

            # Get top down prompts
            if self.look_close_mode == "after_image":
                top_down_prompts = None
            elif self.look_close_mode == "after_prompt":
                top_down_prompts = self.forward(
                    input_ids,
                    media,
                    None,
                    media_config,
                    attention_mask,
                    look_close_positions=look_close_positions,
                    get_top_down_prompts_only=True,
                    original_image_sizes=original_image_sizes,
                )
            else:
                raise NotImplementedError

            instance_id_with_image = torch.LongTensor([0]).to(input_ids.device)

            # For now we still look close after image even when look_close_mode is after_prompt
            if self.look_close_mode == "after_prompt":
                # look_close_positions = [(ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0][-1] for ids in input_ids]
                # look_close_positions = torch.LongTensor(look_close_positions).to(input_ids.device)
                look_close_positions = None

            if getattr(self, "smooth_selection_prob", None) is not None:
                smooth_selection_prob = self.smooth_selection_prob

            inputs_embeds, _, attention_mask, top_down_selection_maps, top_down_selection_probs = self._embed(
                input_ids,
                media,
                media_config,
                None,
                attention_mask,
                top_down_prompts,
                instance_id_with_image,
                smooth_selection_prob=smooth_selection_prob,
                gt_selection_maps=gt_selection_map,
                original_image_sizes=original_image_sizes,
            )
        else:
            inputs_embeds, _, attention_mask = self._embed(input_ids, media, media_config, None, attention_mask)

        outputs = self.llm.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **generation_kwargs)

        if return_selection_probs:
            return outputs, top_down_selection_maps, top_down_selection_probs
        else:
            return outputs
