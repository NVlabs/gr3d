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

import numpy as np
import torch
import torch.nn as nn
import time
from transformers import PretrainedConfig, PreTrainedModel


class RegionExtractorConfig(PretrainedConfig):
    model_type = "region_extractor"

    def __init__(self, region_extractor_type: str = None, **kwargs):
        super().__init__()
        self.region_extractor_type = region_extractor_type


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MaskCatAndPoolBins(nn.Module):
    def __init__(self, mask_threshold=0.5, grid_bins=3):
        super().__init__()
        self.mask_threshold = mask_threshold
        self.grid_bins = grid_bins

    def _grid_expand(self, mask_resized):
        """
        mask_resized: (M, Hf, Wf)
        returns: (M*K*K, Hf*Wf) where each row is (mask ∩ grid-bin) flattened
        """
        if self.grid_bins is None or self.grid_bins <= 1:
            return mask_resized.flatten(start_dim=1)  # (M, L)

        M, Hf, Wf = mask_resized.shape
        K = self.grid_bins
        h_bins = torch.linspace(0, Hf, K + 1, device=mask_resized.device).round().long()
        w_bins = torch.linspace(0, Wf, K + 1, device=mask_resized.device).round().long()

        rows = []
        # for each mask channel
        for m in range(M):
            m_hw = mask_resized[m]  # (Hf, Wf)
            # split into KxK bins
            for i in range(K):
                h0, h1 = h_bins[i].item(), h_bins[i+1].item()
                for j in range(K):
                    w0, w1 = w_bins[j].item(), w_bins[j+1].item()
                    # build a sparse row: zero everywhere except bin area
                    row = torch.zeros((Hf, Wf), dtype=m_hw.dtype, device=m_hw.device)
                    if h1 > h0 and w1 > w0:
                        row[h0:h1, w0:w1] = m_hw[h0:h1, w0:w1]
                    rows.append(row.flatten())  # (L,)
        return torch.stack(rows, dim=0)  # (M*K*K, L)


    def forward(self, x, mask_list, block_lengths, return_list=False, return_mask=False):
        batch_size = x.size(0)
        if mask_list is None:
            mask_list = [None] * batch_size
        if len(mask_list) != batch_size:
            raise ValueError("Length of mask_list must match batch size.")
        if int(np.sum(block_lengths)) != batch_size:
            raise ValueError(f"Sum of block_lengths must equal the batch size. {block_lengths} != {batch_size}")
        # print("mask_list length: ", len(mask_list))
        fused_embeds = []  # fused output per block
        start_idx = 0
        for length in block_lengths:
            if length == 0:
                fused_embeds.append(None)
                continue

            # For each block, we accumulate features and masks from all samples
            features_cat = []  # to hold [L, C] tensors
            masks_cat = []  # to hold corresponding masks [M, L]
            # print(length)
            for i in range(start_idx, start_idx + length):
                # Here, we assume x[i] is of shape [L, C] and mask_list[i] is [M, IH, IW]
                mask = mask_list[i]
                if mask is None:
                    continue  # TODO: check this, if so should be none for all samples in block length
                L = x.size(1)
                mask_hw = mask.size(-1) * mask.size(-2)
                scale_factor = (L / mask_hw) ** 0.5

                # Resize mask as before:
                mask_resized = nn.functional.interpolate(
                    mask.detach().float()[None, ...], scale_factor=scale_factor, mode="nearest"
                ).to(x.dtype)[0]

                # Expand each mask channel into KxK bins (or keep as 1 bin if grid_bins None/1)
                mask_rows = self._grid_expand(mask_resized)  # (M*K*K, L) or (M, L)

                features_cat.append(x[i])  # shape: [L, C]
                masks_cat.append(mask_rows)  # shape: [M, L]

            if len(features_cat) == 0:
                fused_embeds.append(None)
            else:
                # Concatenate along the spatial dimension.
                features_cat = torch.cat(features_cat, dim=0)  # shape: [total_L, C]
                masks_cat = torch.cat(masks_cat, dim=1)  # shape: [M, total_L]
                # Compute normalization factor (for each mask channel M)
                # print("masks_cat shape: ", masks_cat.shape)
                denorm = masks_cat.sum(dim=-1, keepdim=True) + 1e-8  # shape: [M, 1]
                # Weighted pooling over the concatenated spatial dimension.
                fused_tensor = torch.einsum("lc,ml->mc", features_cat, masks_cat / denorm)
                fused_embeds.append(fused_tensor)
            start_idx += length

        # If returning a single tensor, ignore any fused blocks that are None.
        valid_fused = [embed for embed in fused_embeds if embed is not None]

        if return_list:
            return fused_embeds
        else:
            if len(valid_fused) > 0:
                fused_cat = torch.cat(valid_fused, dim=0)

                if self.grid_bins is None or self.grid_bins <= 1:
                    return fused_cat

                K2 = self.grid_bins * self.grid_bins
                folded_per_block = []
                for e in valid_fused:
                    T, C = e.shape  # T = M_block * K2
                    if T % K2 != 0:
                        raise RuntimeError(f"Row count {T} not divisible by K^2={K2}. Check grid_bins/order.")
                    M_block = T // K2
                    folded_per_block.append(e.contiguous().view(M_block, K2 * C))  # (M_block, C*K^2)
                return torch.cat(folded_per_block, dim=0)  # (sum M_block, C*K^2)

            else:
                return None



class MaskCatAndPool(nn.Module):
    def __init__(self, mask_threshold=0.5):
        super().__init__()
        self.mask_threshold = mask_threshold

    def forward(self, x, mask_list, block_lengths, return_list=False, return_mask=False):
        start_time = time.time()
        batch_size = x.size(0)
        if mask_list is None:
            mask_list = [None] * batch_size
        if len(mask_list) != batch_size:
            raise ValueError("Length of mask_list must match batch size.")
        if int(np.sum(block_lengths)) != batch_size:
            raise ValueError(f"Sum of block_lengths must equal the batch size. {block_lengths} != {batch_size}")
        # print("mask_list length: ", len(mask_list))
        fused_embeds = []  # fused output per block
        start_idx = 0
        for length in block_lengths:
            if length == 0:
                fused_embeds.append(None)
                continue

            # For each block, we accumulate features and masks from all samples
            features_cat = []  # to hold [L, C] tensors
            masks_cat = []  # to hold corresponding masks [M, L]
            # print(length)
            for i in range(start_idx, start_idx + length):
                # Here, we assume x[i] is of shape [L, C] and mask_list[i] is [M, IH, IW]
                mask = mask_list[i]
                if mask is None:
                    continue  # TODO: check this, if so should be none for all samples in block length
                L = x.size(1)
                mask_hw = mask.size(-1) * mask.size(-2)
                scale_factor = (L / mask_hw) ** 0.5

                # Resize mask as before:
                mask_resized = nn.functional.interpolate(
                    mask.detach().float()[None, ...], scale_factor=scale_factor, mode="bilinear", align_corners=False
                ).to(x.dtype)[0]

                # Flatten the spatial dimensions: shape becomes [M, L].
                mask_flat = mask_resized.flatten(start_dim=1)

                features_cat.append(x[i])  # shape: [L, C]
                masks_cat.append(mask_flat)  # shape: [M, L]

            if len(features_cat) == 0:
                fused_embeds.append(None)
            else:
                # Concatenate along the spatial dimension.
                features_cat = torch.cat(features_cat, dim=0)  # shape: [total_L, C]
                masks_cat = torch.cat(masks_cat, dim=1)  # shape: [M, total_L]
                # Compute normalization factor (for each mask channel M)
                # print("masks_cat shape: ", masks_cat.shape)
                denorm = masks_cat.sum(dim=-1, keepdim=True) + 1e-8  # shape: [M, 1]
                # Weighted pooling over the concatenated spatial dimension.
                fused_tensor = torch.einsum("lc,ml->mc", features_cat, masks_cat / denorm)
                fused_embeds.append(fused_tensor)
            start_idx += length

        # If returning a single tensor, ignore any fused blocks that are None.
        valid_fused = [embed for embed in fused_embeds if embed is not None]
        end_time = time.time()
        print(f"MaskCatAndPool time: {end_time - start_time}")
        if return_list:
            return fused_embeds
        else:
            if len(valid_fused) > 0:
                fused_cat = torch.cat(valid_fused, dim=0)
                return fused_cat
            else:
                return None


class RegionExtractor(PreTrainedModel):
    config_class = RegionExtractorConfig

    def __init__(self, region_extractor_cfg: RegionExtractorConfig, config: PretrainedConfig):
        super().__init__(region_extractor_cfg)
        region_extractor_type = region_extractor_cfg.region_extractor_type

        if region_extractor_type == "regiongpt":
            self.mask_pooling = MaskCatAndPool()
            self.projector = nn.Linear(config.mm_hidden_size, config.hidden_size)
        elif region_extractor_type == "regiongpt_v2":
            self.mask_pooling = MaskCatAndPoolBins(grid_bins=3)
            self.projector = nn.Linear(config.mm_hidden_size*3*3, config.hidden_size)
        else:
            raise NotImplementedError(f"{region_extractor_type} not implemented")

    def extract_region_features(self, hres_tower_features, masks, block_lengths, connector):
        # assume is already flattened -> 'N (H W) C'
        if self.config.region_extractor_type in ["regiongpt", "regiongpt_v2"]:
            _mask_embeds = self.mask_pooling(hres_tower_features, masks, block_lengths, return_list=False)
            if _mask_embeds is not None:
                mask_embeds = connector(_mask_embeds)
            else:
                mask_embeds = None
        else:
            raise NotImplementedError(f"{self.config.region_extractor_type} not implemented")
        return mask_embeds

    def forward(self, image_features, masks, block_lengths, *args, **kwargs):
        # torch.distributed.breakpoint()
        mask_embeds = self.extract_region_features(image_features, masks, block_lengths, self.projector)
        
        if self.config.region_extractor_type == "regiongpt":

            # dummy_mask_input = [torch.ones(1, 448, 448).to(image_features[0].device)]
            # dummy_mask_embeds = self.extract_region_features(image_features[:1], dummy_mask_input, [1], self.projector)

            # generate dummy mask feature
            dummy_image_feat = image_features[0].mean(0, keepdim=True)
            dummy_mask_embeds = self.projector(dummy_image_feat)



        elif self.config.region_extractor_type == "regiongpt_v2":
            dummy_image_feat = image_features[0].mean(0, keepdim=True)
            dummy_image_feat_expanded = dummy_image_feat.repeat(1, 9)
            dummy_mask_embeds = self.projector(dummy_image_feat_expanded)

        return mask_embeds, dummy_mask_embeds
