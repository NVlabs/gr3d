import copy
import glob
import numpy as np
import os
import random
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from llava.constants import DEFAULT_IMAGE_TOKEN
from llava.data.base import BaseDataset
from llava.data.dataset_impl.utils import _process_image, _remove_media_tokens
from llava.media import Image, Video, VGGTFeature, Depth
from llava.mm_utils import (
    dynamic_process_images_and_prompt,
    dynamic_process_images_for_perception,
    dynamic_process_masks,
    dynamic_s2_process_images_and_prompt,
    get_original_image_size,
    process_images,
    process_masks,
    process_xyzs,
    dynamic_process_xyzs,
    check_and_resize_pointmaps,
    normalize_list_of_coords,
    process_depth,
)
from llava.train.args import DataArguments
from llava.utils import io, make_list
from llava.utils.logging import logger
from llava.utils.media import extract_media
from llava.utils.tokenizer import preprocess_conversation

__all__ = [
    "LLaVACOTDataset",
]

def _process_xyz(xyzs: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_xyzs(xyzs, data_args.image_processor, data_args)


class LLaVACOTDataset(BaseDataset):
    def __init__(
        self, data_path: str, media_dir: Optional[str] = None, depth_dir: Optional[str] = None, vggt_dir: Optional[str] = None, name=str, cot_relabel_path=None, is_video=False, portion: Optional[float] = None, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.vggt_dir = vggt_dir
        self.depth_dir = depth_dir
        self.instances = io.load(self.data_path)
        self.portion = portion
        if self.portion is not None:
            step = int(1 / self.portion)
            self.instances = self.instances[::step]
        global_batch_size = kwargs["global_batch_size"]
        self.is_video = is_video or any(["video" in instance for instance in self.instances])
        self.enable_dynamic_res = self.data_args.image_aspect_ratio == "dynamic" and not self.is_video
        self.enable_dynamic_res_s2 = self.data_args.image_aspect_ratio == "dynamic_s2" and not self.is_video

        self.name = name
        self.cot_relabel_path = io.load(cot_relabel_path) if cot_relabel_path is not None else None

        count = 0
        avaliable_dst = set()
        for k, v in self.cot_relabel_path.items():
            if name in k:
                count += 1
        logger.info(
            f"Total number of cot relabeled conversations in {name}: {count}, original instances: {len(self.instances)}"
        )

        residual = global_batch_size - len(self.instances) % global_batch_size
        if residual != global_batch_size:
            if global_batch_size // len(self.instances) >= 2:
                self.instances = self.instances * (global_batch_size // len(self.instances))
                residual = global_batch_size - len(self.instances) % global_batch_size
            selected_elements = random.sample(range(len(self.instances)), residual)
            additional_instance = [self.instances[i] for i in selected_elements]
            self.instances.extend(additional_instance)

    def process(self, instance: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        messages = copy.deepcopy(instance["conversations"])
        uid = f"{self.name}/{index}-{0}"


        if self.depth_dir is None:
            print(f"Depth directory is not set, should investigate!")

        # Extract media from the instance
        medias = []
        if "image" in instance:
            for image_path in make_list(instance["image"]):
                medias.append(Image(os.path.join(self.media_dir, image_path)))

                if self.data_args.enable_points and self.depth_dir is not None:
                    image_path_without_extension = os.path.splitext(image_path)[0]
                    medias.append(Depth(os.path.join(self.depth_dir, f"{image_path_without_extension}.png")))

            if self.data_args.max_num_images is not None:
                raise NotImplementedError("max_num_images not supported for points")

        # NOTE(ligeng): quick workaround for idefics2_sft
        if "images" in instance:
            for image_path in make_list(instance["images"]):
                medias.append(Image(os.path.join(self.media_dir, image_path)))

                if self.data_args.enable_points and self.depth_dir is not None:
                    image_path_without_extension = os.path.splitext(image_path)[0]
                    medias.append(Depth(os.path.join(self.depth_dir, f"{image_path_without_extension}.png")))

            if self.data_args.max_num_images is not None:
                raise NotImplementedError("max_num_images not supported for points")

        if "video" in instance:
            for video_path in make_list(instance["video"]):
                medias.append(Video(os.path.join(self.media_dir, video_path)))

        # NOTE(rvila): supporting vggt feature distillation
        if self.data_args.enable_vggt_feature and self.vggt_dir is not None:

            if "image" in instance or "images" in instance:
                image_list = make_list(instance.get("image", instance.get("images")))
                vggt_path = None

                if len(image_list) == 1:
                    image_subpath = os.path.splitext(image_list[0])[0]
                    vggt_path = os.path.join(self.vggt_dir, f"{image_subpath}.npz")
                elif len(image_list) > 1 and "id" in instance:
                    vggt_path = os.path.join(self.vggt_dir, f"{instance['id']}.npz")

                # Try primary vggt_path if defined
                if vggt_path and os.path.isfile(vggt_path):
                    medias.append(VGGTFeature(vggt_path))
                # Fallback to using instance id if available
                elif "id" in instance:
                    fallback_path = os.path.join(self.vggt_dir, f"{instance['id']}.npz")
                    if os.path.isfile(fallback_path):
                        medias.append(VGGTFeature(fallback_path))
                    else:
                        pass
                        # print(f"VGGT feature file {vggt_path} / {fallback_path} does not exist, skip adding VGGT feature to this instance")
            else:
                pass  # No image key, do nothing

        if self.cot_relabel_path is not None and uid in self.cot_relabel_path and len(self.cot_relabel_path[uid]) > 0:
            logger.info(f"Overriding COT relabeled conversation '{uid}'")
            messages = self.cot_relabel_path[uid]

        # Remove media tokens from messages
        for message in messages:
            message["value"] = _remove_media_tokens(message["value"])

        # Add media to the beginning of the first message
        messages[0]["value"] = medias + [messages[0]["value"]]
        return messages

    def __getitem__(self, index: int) -> Dict[str, Any]:
        instance = self.instances[index]

        if self.data_args.is_vggt_dummy_process:
            return self.vggt_dummy_process(instance)

        try:
            # Process instance to conversation
            conversation = self.process(instance, index)

            # Extract media from conversation
            media = extract_media(conversation, self.data_args)

            # Process media
            if "image" in media:
                if self.enable_dynamic_res_s2:
                    processed_images, block_sizes = dynamic_s2_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )
                    conversation[0]["value"] = processed_prompt
                else:
                    processed_images = _process_image(media["image"], self.data_args)
                    block_lengths = [1] * processed_images.size(0)
                original_image_sizes = [get_original_image_size(img) for img in media["image"]]
            
            if ("depth" in media) and self.data_args.enable_points:
                xyzs = [process_depth(depth, use_fixed_pinhole=self.data_args.use_fixed_pinhole) for depth in media["depth"]]
                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for depth")
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs = dynamic_process_xyzs(xyzs, self.data_args)  # processed_xyzs = (x,448,448,3)
                else:
                    processed_xyzs = _process_xyz(xyzs, self.data_args)


            if "vggt_feature" in media and self.data_args.enable_vggt_feature:
                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for vggt_feature")
                else:
                    # NOTE(anchiehc): supporting both dynamic res and resize
                    # prepend `None`` based on block_lengths, only last block (thumbnail) is not None
                    assert len(media["vggt_feature"]) == np.sum(block_lengths), f"vggt_feature: {len(media['vggt_feature'])}, block_lengths: {np.sum(block_lengths)}"
                    processed_vggt_features = []
                    block_idx = 0
                    for image_idx, block_length in enumerate(block_lengths):
                        for _ in range(block_length):
                            vggt_feature = torch.from_numpy(media["vggt_feature"][block_idx])
                            if vggt_feature.shape[1] != 14 and vggt_feature.shape[2] != 14:
                                vggt_feature = vggt_feature.permute(0, 3, 1, 2).contiguous()
                                S, D, p_H, p_W = vggt_feature.shape
                                vggt_feature = torch.nn.functional.adaptive_avg_pool2d(vggt_feature, (14, 14)).view(S, D, 14, 14)
                                vggt_feature = vggt_feature.view(S, D, 14 * 14).permute(0, 2, 1).contiguous()
                                processed_vggt_features.append(vggt_feature)
                            else:
                                vggt_feature = vggt_feature.view(1, 14 * 14, 2048)
                                processed_vggt_features.append(vggt_feature)

                            block_idx += 1


            # Prepare "input_ids" and "labels" for training
            data = preprocess_conversation(
                conversation, self.tokenizer, no_system_prompt=self.prepend_empty_system_prompt
            )

            if "image" in media:
                data["image"] = processed_images
                data["original_image_sizes"] = original_image_sizes
                if self.enable_dynamic_res_s2:
                    data["block_sizes"] = block_sizes

                if self.enable_dynamic_res_s2:
                    data["block_sizes"] = block_sizes

                data["block_lengths"] = [block_lengths]
                num_images = processed_images.size(0)
            else:
                data["block_lengths"] = [[0]]
                num_images = 0

            if "points" in media or "depth" in media:
                data["points"] = processed_xyzs
                assert processed_xyzs.size(0) == processed_images.size(0), f"points: {processed_xyzs.shape}, image: {processed_images.shape}"
            else:
                data["points"] = [None] * num_images

            if self.data_args.enable_vggt_feature:
                if "vggt_feature" in media:
                    data["vggt_feature"] = processed_vggt_features
                    assert len(data["vggt_feature"]) == num_images
                else:
                    data["vggt_feature"] = [None] * num_images

            data["mask"] = [None] * num_images  # handle multi image inputs

        except Exception as e:
            # logger.exception(f"Error processing instance '{instance}': '{e}'. Resampling.")
            return self.__getitem__(random.randint(0, len(self.instances) - 1))

        # except Exception as e:
        #     logger.exception(f"Error processing instance '{instance}': '{e}'.")
        #     raise e
        #     # return self.__getitem__(random.randint(0, len(self.instances) - 1))

        return data


def process_multi_img(self, instance: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
    messages = copy.deepcopy(instance["conversations"])
    uid = f"{self.name}/{index}-{0}"

    # Extract media from the instance
    medias = []
    if "image" in instance:
        for image_path in make_list(instance["image"]):
            medias.append(Image(os.path.join(self.media_dir, image_path)))

    # NOTE(ligeng): quick workaround for idefics2_sft
    if "images" in instance:
        for image_path in make_list(instance["images"]):
            medias.append(Image(os.path.join(self.media_dir, image_path)))

    if "video" in instance:
        for video_path in make_list(instance["video"]):
            medias.append(Video(os.path.join(self.media_dir, video_path)))

    cot_relabel = False
    # replace all <image> tokens in the messages
    for idx1, msg in enumerate(messages):
        # value = messages[0]["value"]
        value = messages[idx1]["value"]
        img_tok_len = len(DEFAULT_IMAGE_TOKEN)
        new_value = []

        while value.find(DEFAULT_IMAGE_TOKEN) >= 0:  # still has <image>
            idx = value.find(DEFAULT_IMAGE_TOKEN)
            if idx > 0:
                new_value.append(value[:idx])
            new_value.append(medias.pop(0))
            value = value[idx + img_tok_len :]

        if self.cot_relabel_path is not None and uid in self.cot_relabel_path:
            try:
                logger.info(f"[COT] Overriding relabeled conversation '{uid}/{idx1}'")
                value = self.cot_relabel_path[uid][idx1]["value"]
            except IndexError as e:
                logger.warning(
                    f"[COT] IndexError: {uid}/{idx1} {len(self.cot_relabel_path[uid])}, using original captions"
                )

        new_value.append(value)
        messages[idx1]["value"] = new_value

    # pprint(messages); input()
    assert len(medias) == 0, f"#Num of <images> does not match the number of images in the instance. {instance}"

    return messages
