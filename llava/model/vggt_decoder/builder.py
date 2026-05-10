import os

import torch
from transformers import PretrainedConfig, PreTrainedModel

from .base_vggt_decoder import VGGTDecoder, VGGTDecoderConfig


def build_vggt_decoder(model_name_or_path: str, config: PretrainedConfig) -> PreTrainedModel:
    if model_name_or_path is None:
        return None

    if config.resume_path and os.path.exists(model_name_or_path):
        print(f"Resume VGG-T decoder from path {model_name_or_path}.")
        return VGGTDecoder.from_pretrained(model_name_or_path, config, torch_dtype=eval(config.model_dtype))

    ## build from scratch
    else:
        print("WARNING: Building VGG-T decoder from scratch!")
        vggt_decoder_cfg = VGGTDecoderConfig(model_name_or_path)
        vggt_decoder = VGGTDecoder(vggt_decoder_cfg, config).to(eval(config.model_dtype))
        return vggt_decoder
