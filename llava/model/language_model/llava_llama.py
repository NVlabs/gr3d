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

# This file is modified from https://github.com/haotian-liu/LLaVA/


import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from llava.model.loss import soft_cross_entropy
from llava.model.utils.packing import set_seqlens_in_batch
from llava.train.sequence_parallel.globals import get_pg_manager
from llava.utils.logging import logger

from ...train.utils import calculate_loss_weight
from ..configuration_llava import LlavaConfig
from ..llava_arch import LlavaMetaForCausalLM, LlavaMetaModel


class LlavaLlamaConfig(LlavaConfig):
    model_type = "llava_llama"


# FIXME we will follow the convention to add a new class for CausalLM in the future
class LlavaLlamaModel(LlavaMetaModel, LlavaMetaForCausalLM, PreTrainedModel):
    config_class = LlavaLlamaConfig
    main_input_name = "input_embeds"
    supports_gradient_checkpointing = True
    _supports_flash_attn_2 = True

    def __init__(self, config: LlavaLlamaConfig = None, *args, **kwargs) -> None:
        super().__init__(config)
        self.init_vlm(config=config, *args, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Optional[Union[str, os.PathLike]],
        *model_args,
        config: Optional[Union[PretrainedConfig, str, os.PathLike]] = None,
        cache_dir: Optional[Union[str, os.PathLike]] = None,
        ignore_mismatched_sizes: bool = False,
        force_download: bool = False,
        local_files_only: bool = False,
        token: Optional[Union[str, bool]] = None,
        revision: str = "main",
        use_safetensors: bool = None,
        **kwargs,
    ):
        if hasattr(cls, "load_pretrained"):
            return cls.load_pretrained(
                pretrained_model_name_or_path,
                *model_args,
                config=config,
                cache_dir=cache_dir,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                revision=revision,
                use_safetensors=use_safetensors,
                **kwargs,
            )
        return super(LlavaLlamaModel).from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            config=config,
            cache_dir=cache_dir,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            use_safetensors=use_safetensors,
            **kwargs,
        )

    def compute_perception_loss(self, outputs, vggt_masks, perception_features):
        if perception_features is None:
            assert vggt_masks.sum() == 0, f"perception_features is None but vggt_masks is not empty {vggt_masks.sum().item()}"
            perception_features = torch.zeros(1, 16 * 16, 1024, device=outputs.hidden_states[-1].device, dtype=outputs.hidden_states[-1].dtype)
            vggt_masks[0, :257] = True
            is_dummy = True
        else:
            is_dummy = False
        
        S, L, D = perception_features.shape
        patch_h, patch_w = 16, 16
        last_hidden_states = outputs.hidden_states[-1]
        _, _, llm_hidden_dim = last_hidden_states.shape
        
        try:
            llm_image_features = last_hidden_states[vggt_masks.bool()].view(-1, 257, llm_hidden_dim)
        except:
            # NOTE(anchiehc): a hack to handle partially truncated images
            vggt_masks[:, :] = False
            vggt_masks[0, :257] = True
            llm_image_features = last_hidden_states[vggt_masks.bool()].view(-1, 257, llm_hidden_dim)
            is_dummy = True
            logger.warning(f"Perception loss is dummy because of partially truncated images")

        llm_image_features = llm_image_features[:, :-1, :] # ignore last dim of 257, it is \n token

        if self.config.vggt_loss_type == "dino_direct":
            projected_features = self.get_vggt_decoder()(llm_image_features)

        elif self.config.vggt_loss_type == "dino_direct_no_proj":
            projected_features = llm_image_features

        if is_dummy:
            return F.l1_loss(projected_features, projected_features.detach()) * 0.0
        
        projected_features = projected_features.view(S, patch_h, patch_w, -1).permute(0, 3, 1, 2).contiguous()
        perception_features = perception_features.view(S, patch_h, patch_w, -1).permute(0, 3, 1, 2).contiguous()
        
        patch_h, patch_w = 8, 8
        projected_features = F.adaptive_avg_pool2d(projected_features, (patch_h, patch_w)).permute(0, 2, 3, 1).contiguous().view(S, patch_h*patch_w, -1)
        perception_features = F.adaptive_avg_pool2d(perception_features, (patch_h, patch_w)).permute(0, 2, 3, 1).contiguous().view(S, patch_h*patch_w, -1)

        projected_features = projected_features.permute(0, 2, 1) # B, C, # tokens
        perception_features = perception_features.permute(0, 2, 1) # B, C, # tokens

        projected_features_norm = projected_features / projected_features.norm(dim=1, keepdim=True)
        perception_features_norm = perception_features / perception_features.norm(dim=1, keepdim=True)

        projected_features_corrs = torch.matmul(projected_features_norm.permute(0, 2, 1), projected_features_norm).reshape(S, patch_h*patch_w, patch_h, patch_w)
        perception_features_corrs = torch.matmul(perception_features_norm.permute(0, 2, 1), perception_features_norm).reshape(S, patch_h*patch_w, patch_h, patch_w)

        perception_loss = F.binary_cross_entropy_with_logits(projected_features_corrs.flatten(-2, -1), (perception_features_corrs.flatten(-2, -1) > 0).to(projected_features_corrs.dtype))

        return perception_loss * 0.25

    def compute_vggt_loss_v2(self, outputs, vggt_masks, vggt_features, layer_idx=None, spatial_feature_block_lengths=None):
        # Prepare vggt_features
        adjusted_lengths = [l if m is not None else 0 for l, m in zip(spatial_feature_block_lengths, vggt_features)]
        vggt_features = [vggt_feature for vggt_feature in vggt_features if vggt_feature is not None]
        if len(vggt_features) == 0:
            is_dummy = True
            vggt_masks[0, :122] = True
            # return None
        else:
            is_dummy = False
            vggt_features = torch.cat(vggt_features, dim=0) # [128, 14 * 14, 2048]
        
            # NOTE(anchiehc): squeeze the batch dimension, should remove after for next version
            vggt_features = vggt_features.squeeze(1)

            # vggt_features = vggt_features.permute(0, 2, 3, 1).contiguous()
            # patch_feature = vggt_features[:, 5:, :, :].view(vggt_features.shape[0], -1, 8192)
            # camera_feature = vggt_features[:, 0, :, -1].view(vggt_features.shape[0], 2048)
            S, vggt_patch_H, vggt_patch_W, vggt_D = vggt_features.shape

        # Prepare image_features
        if layer_idx is None:
            # use last layer
            last_hidden_states = outputs.hidden_states[-1] # [1, 15878, 3584]
        else:
            # use specific layer
            last_hidden_states = outputs.hidden_states[layer_idx] # [1, 15878, 3584]

        _, _, llm_hidden_dim = last_hidden_states.shape

        try:
            image_features = last_hidden_states[vggt_masks.bool()].view(-1, 122, llm_hidden_dim)
        except:
            # NOTE(anchiehc): a hack to handle partially truncated images
            vggt_masks[:, :] = False
            vggt_masks[0, :122] = True
            image_features = last_hidden_states[vggt_masks.bool()].view(-1, 122, llm_hidden_dim)
            is_dummy = True
            logger.warning(f"VGGT loss is dummy because of partially truncated images")

        image_features = image_features[:, :-1, :] # ignore last dim of 122, it is \n token

        if self.get_vggt_decoder().vggt_decoder_type == "linear5":
            point_features_proj, camera_features_proj = self.get_vggt_decoder()(image_features)
        else:
            image_features_proj = self.get_vggt_decoder()(image_features)
        
        if is_dummy:
            # image_features_proj = torch.cat([point_features_proj, camera_features_proj], dim=1).view(S, L, D)
            vggt_loss = F.l1_loss(image_features_proj, image_features_proj.detach())
        else:
            # torch.distributed.breakpoint()
            if self.config.vggt_loss_type == "self_contrastive":
                vggt_features = vggt_features.permute(0, 3, 1, 2).contiguous()
                image_features_proj = image_features_proj.permute(0, 3, 1, 2).contiguous()

                vggt_features = F.adaptive_avg_pool2d(vggt_features, (14, 14)).view(S, vggt_D, 14, 14)
                image_features_proj = F.adaptive_avg_pool2d(image_features_proj, (14, 14)).view(S, vggt_D, 14, 14)

                vggt_features = vggt_features.view(S, vggt_D, 14*14).permute(0, 2, 1).contiguous().view(S*14*14, vggt_D)
                image_features_proj = image_features_proj.view(S, vggt_D, 14*14).permute(0, 2, 1).contiguous().view(S*14*14, vggt_D)

                feature_proj_norm = image_features_proj / image_features_proj.norm(dim=-1, p=2, keepdim=True)
                feature_3d_norm = vggt_features / vggt_features.norm(dim=-1, p=2, keepdim=True) # (L, D)

                feature_sim = torch.matmul(feature_proj_norm, feature_proj_norm.transpose(0, 1))
                feature_3d_sim = torch.matmul(feature_3d_norm, feature_3d_norm.transpose(0, 1))
                
                vggt_loss = F.l1_loss(feature_sim, feature_3d_sim.detach())

            elif self.config.vggt_loss_type == "pi3_direct":
                vggt_loss = F.l1_loss(image_features_proj, vggt_features.detach())
            elif self.config.vggt_loss_type == "pi3_direct_linear":
                camera_loss = F.mse_loss(camera_features_proj.view(S, L, 512), vggt_features[:, :, 1024:].detach()) * 0.5
                point_loss = F.mse_loss(point_features_proj.view(S, L, 1024), vggt_features[:, :, :1024].detach()) * 0.5
                vggt_loss = camera_loss + point_loss
                print(f"VGGT loss (point): {point_loss.item()}, camera: {camera_loss.item()}")
            elif self.config.vggt_loss_type == "pi3_direct_linear_nocamera":
                camera_loss = F.mse_loss(camera_features_proj.view(S, L, 512), vggt_features[:, :, 1024:].detach()) * 0.5
                point_loss = F.mse_loss(point_features_proj.view(S, L, 1024), vggt_features[:, :, :1024].detach()) * 0.5
                vggt_loss = (camera_loss * 0) + point_loss
                print(f"VGGT loss (w/o camera): {vggt_loss.item()}")

            elif self.config.vggt_loss_type == "pi3_direct_linear_depth":
                point_loss = F.mse_loss(point_features_proj.view(S, L, D), patch_feature) * 0.5
                camera_loss = F.mse_loss(camera_features_proj.view(S, 2048), camera_feature) * 0.5
                vggt_loss = camera_loss + point_loss
                print(f"VGGT loss (point): {point_loss.item()}, camera: {camera_loss.item()}")
            else:
                raise ValueError(f"Unknown VGGT loss type: {self.config.vggt_loss_type}")

        
        if is_dummy:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            device = torch.cuda.current_device()
            print(f"[Rank {rank} | Device {device}] Dummy VGGT loss: {vggt_loss.item()}")
            vggt_loss = vggt_loss * 0.0

        return vggt_loss


    def compute_vggt_loss(self, outputs, vggt_masks, vggt_features, layer_idx=None, spatial_feature_block_lengths=None):
        # Prepare vggt_features
        adjusted_lengths = [l if m is not None else 0 for l, m in zip(spatial_feature_block_lengths, vggt_features)]
        vggt_features = [vggt_feature for vggt_feature in vggt_features if vggt_feature is not None]
        if len(vggt_features) == 0:
            is_dummy = True
            vggt_features = torch.zeros(1, 36 * 36, 1024+512, device=outputs.hidden_states[-1].device, dtype=outputs.hidden_states[-1].dtype)
            vggt_masks[0, :122] = True
            # return None
        else:
            is_dummy = False
            vggt_features = torch.cat(vggt_features, dim=0) # [128, 14 * 14, 2048]
        
        S, L, D = vggt_features.shape

        # Prepare image_features
        if layer_idx is None:
            # use last layer
            last_hidden_states = outputs.hidden_states[-1] # [1, 15878, 3584]
        else:
            # use specific layer
            last_hidden_states = outputs.hidden_states[layer_idx] # [1, 15878, 3584]

        _, _, llm_hidden_dim = last_hidden_states.shape

        try:
            image_features = last_hidden_states[vggt_masks.bool()].view(-1, 122, llm_hidden_dim)
        except:
            # NOTE(anchiehc): a hack to handle partially truncated images
            vggt_masks[:, :] = False
            vggt_masks[0, :122] = True
            image_features = last_hidden_states[vggt_masks.bool()].view(-1, 122, llm_hidden_dim)
            is_dummy = True
            logger.warning(f"VGGT loss is dummy because of partially truncated images")

        image_features = image_features[:, :-1, :] # ignore last dim of 122, it is \n token
        

        if self.get_vggt_decoder().vggt_decoder_type in ["perceiver", "perceiver2"]:
            image_features_proj = self.get_vggt_decoder()(image_features)
            image_features_proj = image_features_proj.view(S, 14, 14, D).contiguous().view(S * 14 * 14, D)
        elif self.get_vggt_decoder().vggt_decoder_type == "linear4":
            point_features_proj, camera_features_proj = self.get_vggt_decoder()(image_features)
            if is_dummy:
                image_features_proj = torch.cat([point_features_proj, camera_features_proj], dim=1).view(S, L, D)

        elif self.get_vggt_decoder().vggt_decoder_type == "perceiver3":
            assert self.config.vggt_loss_type == "pi3_direct"
            # feature_chunks = torch.split(image_features, spatial_feature_block_lengths, dim=0)
            feature_chunks = [c for c in torch.split(image_features, adjusted_lengths, dim=0) if c.shape[0] > 0]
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
        else:
            image_features_proj = self.get_vggt_decoder()(image_features)
            image_features_proj = image_features_proj.view(S, 32, 32, D).permute(0, 3, 1, 2).contiguous()
            image_features_proj = F.adaptive_avg_pool2d(image_features_proj, (14, 14)).view(S, D, 14, 14)
            image_features_proj = image_features_proj.view(S, D, 14 * 14).permute(0, 2, 1).contiguous().view(S * 14 * 14, D)

        # Compute similarity
        
        if is_dummy:
            image_features_proj = torch.cat([point_features_proj, camera_features_proj], dim=1).view(S, L, D)
            vggt_loss = F.l1_loss(image_features_proj, image_features_proj.detach())
        else:
            if self.config.vggt_loss_type == "self_contrastive":
                vggt_features = vggt_features.contiguous().view(S * L, D)
                feature_proj_norm = image_features_proj / image_features_proj.norm(dim=-1, p=2, keepdim=True)
                feature_3d_norm = vggt_features / vggt_features.norm(dim=-1, p=2, keepdim=True) # (L, D)

                feature_sim = torch.matmul(feature_proj_norm, feature_proj_norm.transpose(0, 1))
                feature_3d_sim = torch.matmul(feature_3d_norm, feature_3d_norm.transpose(0, 1))
                
                vggt_loss = F.l1_loss(feature_sim, feature_3d_sim.detach())
            elif self.config.vggt_loss_type == "pi3_direct":
                vggt_loss = F.l1_loss(image_features_proj, vggt_features.detach())
            elif self.config.vggt_loss_type == "pi3_direct_linear" or self.config.vggt_loss_type == "pi3_direct_linear_depth":
                # combined_features = torch.cat([point_features_proj, camera_features_proj], dim=1).view(S, L, D)
                # vggt_loss = F.mse_loss(combined_features, vggt_features.detach()) * 0.5
                # print(f"VGGT loss: {vggt_loss.item()}")
                camera_loss = F.mse_loss(camera_features_proj.view(S, L, 512), vggt_features[:, :, 1024:].detach()) * 0.5
                point_loss = F.mse_loss(point_features_proj.view(S, L, 1024), vggt_features[:, :, :1024].detach()) * 0.5
                vggt_loss = camera_loss + point_loss
                print(f"VGGT loss (point): {point_loss.item()}, camera: {camera_loss.item()}")
            elif self.config.vggt_loss_type == "pi3_direct_linear_nocamera":
                camera_loss = F.mse_loss(camera_features_proj.view(S, L, 512), vggt_features[:, :, 1024:].detach()) * 0.5
                point_loss = F.mse_loss(point_features_proj.view(S, L, 1024), vggt_features[:, :, :1024].detach()) * 0.5
                vggt_loss = (camera_loss * 0) + point_loss
                print(f"VGGT loss (w/o camera): {vggt_loss.item()}")

            # elif self.config.vggt_loss_type == "pi3_direct_linear_l2":
            #     combined_features = torch.cat([point_features_proj, camera_features_proj], dim=1).view(S, L, D)
            #     vggt_loss = F.l2_loss(combined_features, vggt_features.detach()) * 0.5
            #     print(f"VGGT loss: {vggt_loss.item()}")
            # elif self.config.vggt_loss_type == "pi3_direct_linear_nocamera":
            #     camera_loss = F.mse_loss(camera_features_proj.view(S, L, 512), vggt_features[:, :, 1024:].detach()) * 0.5
            #     point_loss = F.mse_loss(point_features_proj.view(S, L, 1024), vggt_features[:, :, :1024].detach()) * 0.5
            #     vggt_loss = (camera_loss * 0) + point_loss
            #     print(f"VGGT loss (w/o camera): {vggt_loss.item()}")

            else:
                raise ValueError(f"Unknown VGGT loss type: {self.config.vggt_loss_type}")

        
        if is_dummy:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            device = torch.cuda.current_device()
            print(f"[Rank {rank} | Device {device}] Dummy VGGT loss: {vggt_loss.item()}")
            vggt_loss = vggt_loss * 0.0

        return vggt_loss

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        media: Optional[Dict[str, List[torch.Tensor]]] = None,
        images: Optional[torch.FloatTensor] = None,
        media_config: Optional[List] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        packing: bool = True,
        force_packing: bool = False,
        seqlens_in_batch: Optional[torch.LongTensor] = None,
        dpo_forward: bool = False,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        self.freezed_module_patch()

        if images is not None:
            if media is not None:
                raise ValueError("Both 'media' and 'images' are provided. Please provide only one.")
            logger.warning("The 'images' argument is deprecated. Please use 'media' instead.")
            media = {"image": images}

        if media_config is None:
            media_config = defaultdict(dict)

        if inputs_embeds is None:
            inputs_embeds, labels, attention_mask, vggt_masks = self._embed(input_ids, media, media_config, labels, attention_mask)

        if self.training and getattr(self.config, "enable_perception_loss", False):
            if self.get_perception_tower() is not None:
                if self.training and len(media["perception_image"]) > 0:
                    perception_images = torch.stack(media["perception_image"], dim=0)
                    perception_features = self.get_perception_tower()(perception_images)
                else:
                    perception_features = None

        if force_packing or (packing and self.training and not dpo_forward):
            if seqlens_in_batch is None:
                seqlens_in_batch = torch.sum(attention_mask, dim=1)
            set_seqlens_in_batch(seqlens_in_batch)

            (inputs_embeds, attention_mask, position_ids, labels, vggt_masks) = self.repack_multimodal_data(
                inputs_embeds, attention_mask, position_ids, labels, vggt_masks
            )

        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            labels=labels,
            output_hidden_states=(self.training and (getattr(self.config, "enable_vggt_loss", False) or getattr(self.config, "enable_perception_loss", False))),
            **kwargs,
        )

        if self.training and getattr(self.config, "enable_perception_loss", False):
            perception_loss = self.compute_perception_loss(outputs, vggt_masks, perception_features)
            if perception_loss is not None:
                print(f"Perception loss: {perception_loss.item()}, og_loss: {outputs.loss.item()}")
                outputs.loss = outputs.loss + perception_loss

        if self.training and getattr(self.config, "enable_vggt_loss", False):
            # torch.distributed.breakpoint()
            if getattr(self.config, "vggt_loss_layer_idx", None) is not None:
                vggt_loss = self.compute_vggt_loss_v2(outputs, vggt_masks, media["vggt_feature"], layer_idx=self.config.vggt_loss_layer_idx, spatial_feature_block_lengths=media_config["image"]["spatial_feature_block_lengths"])
            else:
                vggt_loss = self.compute_vggt_loss_v2(outputs, vggt_masks, media["vggt_feature"], spatial_feature_block_lengths=media_config["image"]["spatial_feature_block_lengths"])
            if vggt_loss is not None:
                # print(f"VGGT loss: {vggt_loss.item()}, og_loss: {outputs.loss.item()}")
                print(f"VGGT loss: {vggt_loss.item()}, og_loss: {outputs.loss.item()}")
                outputs.loss = outputs.loss + vggt_loss

        if self.training and getattr(self.config, "time_token_ids", []):
            outputs.loss = soft_cross_entropy(
                outputs.logits,
                labels,
                soft_tokens=self.config.time_token_ids,
                std=self.config.soft_ce_std,
            )

        # Loss rescale for SP
        if get_pg_manager() is not None:
            loss_weight = calculate_loss_weight(labels)
            outputs.loss = outputs.loss * loss_weight

        if dpo_forward:
            return outputs.logits, labels

        return outputs


AutoConfig.register("llava_llama", LlavaLlamaConfig)
AutoModel.register(LlavaLlamaConfig, LlavaLlamaModel)
