import os, random
import re
import numpy as np
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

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

# from llava.utils.tokenizer import preprocess_conversation
from llava.remote_code.tokenizer_utils import preprocess_conversation
from llava.train.args import DataArguments
from llava.utils import io, make_list
from llava.utils.logging import logger
from llava.utils.media import extract_media


__all__ = ["BaseDataset", "local_load_or_hf_load"]


def prepend_image_indices(s):
    counter = {"idx": 0}
    def repl(match):
        counter["idx"] += 1
        # return f"Image-{counter['idx']}: <image>\n"
        return f"Frame {counter['idx']}: <image>\n"
    
    # replace every <image> with "Image-i: <image>"
    return re.sub(r"<image>", repl, s)


def _process_xyz(xyzs: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_xyzs(xyzs, data_args.image_processor, data_args)

def _process_mask(masks: List[Any], image_hw: tuple, data_args: DataArguments) -> torch.Tensor:
    return process_masks(masks, image_hw, data_args.image_processor, data_args)


def _process_image(images: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_images(images, data_args.image_processor, data_args)

def _process_image_for_perception(images: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_images(images, data_args.perception_processor, data_args, is_perception=True)

def _process_video(videos: List[Any], data_args: DataArguments) -> torch.Tensor:
    return [_process_image(video, data_args) for video in videos]


def local_load_or_hf_load(data_path: str) -> List:
    """
    Load data from either a local file or from Hugging Face Hub.

    Args:
        data_path (str): Path to the data file. Can be a local path or a Hugging Face path.
            For Hugging Face paths, use the following formats:
            - hf://repo_owner/repo_name/path/to/file.json (for model repositories)
            - hf-datasets://repo_owner/repo_name/path/to/file.json (for dataset repositories)

    Returns:
        List: The loaded data as a list / json / npy. See io.load for more details.

    Examples:
        >>> data = local_load_or_hf_load("path/to/local/file.json")
        >>> data = local_load_or_hf_load("hf-datasets://Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json")
    """
    if data_path.startswith(("hf://", "hf-hub://", "hf-dataset://", "hf-datasets://")):
        # hf://Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json
        # hf-datasets://Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json
        repo_type = "dataset" if data_path.startswith(("hf-dataset://", "hf-datasets://")) else "model"
        hf_prefix = data_path.split("://")[0]
        hf_path = data_path.split("://")[-1]  # Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json
        # hf@main://Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json
        # hf@0a5f349://Efficient-Large-Model/thinking_data/chartqa_train_18k/instances.json
        if "@" not in hf_prefix:
            revision = "main"
        else:
            revision = hf_prefix.split("@")[-1]

        segs = hf_path.split("/")
        hf_repo_id = "/".join(segs[:2])  # Efficient-Large-Model/thinking_data
        file_rpath = "/".join(segs[2:])  # chartqa_train_18k/instances.json
        from huggingface_hub import hf_hub_download

        fpath = hf_hub_download(repo_id=hf_repo_id, filename=file_rpath, repo_type=repo_type, revision=revision)
        return io.load(fpath)
    else:
        return io.load(data_path)


class BaseDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        data_args: DataArguments,
        mm_use_bos_eos_tokens: bool,
        unified_audio_encoder: bool,
        no_system_prompt: bool = False,
        prepend_frame_index: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.prepend_empty_system_prompt = no_system_prompt
        self.instances = []
        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False
        # global_batch_size: int,
        self.global_batch_size = kwargs.get("global_batch_size", 1)
        self.normalize_points = False

        # by default, dataset cls will resample on failure
        self.resample_on_failure = kwargs.get("resample_on_failure", True)
        self.system_prompt = kwargs.get("system_prompt", None)

        self.mm_use_bos_eos_tokens = mm_use_bos_eos_tokens
        self.unified_audio_encoder = unified_audio_encoder
        self.prepend_frame_index = prepend_frame_index

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def vggt_dummy_process(self, instance: Dict[str, Any]) -> Dict[str, Any]:
        # Dummy process for VGGT feature extraction, never used in training
        image_list = []
        if "image" in instance:
            image_list = []
            for image_path in make_list(instance["image"]):
                image_list.append(image_path)
            if self.data_args.max_num_images is not None:
                image_list = image_list[: min(self.data_args.max_num_images, len(image_list))]

        if "images" in instance:
            image_list = []
            for image_path in make_list(instance["images"]):
                image_list.append(image_path)
            if self.data_args.max_num_images is not None:
                image_list = image_list[: min(self.data_args.max_num_images, len(image_list))]

        if "video" in instance:
            # raise NotImplementedError(f"Video processing is not yet implemented for VGGT feature extraction")
            video_list = []
            for video_path in make_list(instance["video"]):
                video_list.append(video_path)
        else:
            video_list = None

        data_dict = {
            "image": image_list,
            "media_dir": self.media_dir,
            "vggt_dir": self.vggt_dir,
        }

        if "id" in instance:
            data_dict["id"] = instance["id"]

        if video_list is not None:
            data_dict["video"] = video_list

        if self.pi3_dir is not None:
            data_dict["pi3_dir"] = self.pi3_dir

        if self.depth_dir is not None:
            data_dict["depth_dir"] = self.depth_dir

        if self.points_dir is not None:
            data_dict["points_dir"] = self.points_dir

        return data_dict

    def __getitem__(self, index: int) -> Dict[str, Any]:
        instance = self.instances[index]

        if self.data_args.is_vggt_dummy_process:
            return self.vggt_dummy_process(instance)

        try:
            # Process instance to conversation
            conversation = self.process(instance)

            # Extract media from conversation
            media = extract_media(conversation, self.data_args)

            block_sizes = []
            # Process media
            if "image" in media:
                if self.enable_dynamic_res_s2:
                    processed_images, block_sizes = dynamic_s2_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic" and len(media["image"]) == 1:
                    processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )
                    conversation[0]["value"] = processed_prompt
                else:
                    processed_images = _process_image(media["image"], self.data_args)
                    block_lengths = [1] * processed_images.size(0)
                    if self.prepend_frame_index:
                        conversation[0]["value"] = prepend_image_indices(conversation[0]["value"])

                    # conversation[0]["value"] =  conversation[0]["value"]
                    # print(conversation[0]["value"])
                original_image_sizes = [get_original_image_size(img) for img in media["image"]]
                spatial_feature_block_lengths = block_lengths.copy()

                if self.data_args.enable_perception_loss:
                    if self.enable_dynamic_res_s2:
                        raise NotImplementedError("Dynamic res s2 not implemented for perception")
                    elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                        processed_perception_images = dynamic_process_images_for_perception(media["image"], self.data_args)
                    else:
                        processed_perception_images = _process_image_for_perception(media["image"], self.data_args)

            """
            if "depth" in media:
                processed_depths = _process_image(media["depth"], self.data_args)
            """

            if ("depth" in media) and self.data_args.enable_points:
                xyzs = [process_depth(depth, use_fixed_pinhole=self.data_args.use_fixed_pinhole) for depth in media["depth"]]
                xyzs = check_and_resize_pointmaps(xyzs, media["image"])
                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for depth")
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic" and len(media["image"]) == 1:
                    processed_xyzs = dynamic_process_xyzs(xyzs, self.data_args)  # processed_xyzs = (x,448,448,3)
                else:
                    processed_xyzs = _process_xyz(xyzs, self.data_args)

            if "points" in media:
                if "image" in media:
                    media["points"] = check_and_resize_pointmaps(media["points"], media["image"])
                elif "video" in media and len(media["video"]) == 1:
                    media["points"] = check_and_resize_pointmaps(media["points"], media["video"][0])

                if self.data_args.normalize_points or self.normalize_points:
                    media["points"] = normalize_list_of_coords(media["points"])
                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for points")
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs = dynamic_process_xyzs(media["points"], self.data_args)
                else:
                    processed_xyzs = _process_xyz(media["points"], self.data_args)

                # print(f"processed_xyzs.shape: {processed_xyzs.shape}")

            if "video" in media:
                if self.enable_dynamic_res_s2 and self.data_args.video_max_tiles > 1:
                    processed_images, block_sizes = dynamic_s2_process_images_and_prompt(
                        media["video"][0],
                        conversation[0]["value"],
                        self.data_args,
                        max_tiles=self.data_args.video_max_tiles,
                    )
                    # For HighRes video training, we use <image> token instead of <vila/video>
                    conversation[0]["value"] = processed_prompt.replace("<vila/video>", "")
                elif (
                    self.enable_dynamic_res
                    and self.data_args.image_aspect_ratio == "dynamic"
                    and self.data_args.video_max_tiles > 1
                ):
                    processed_images, processed_prompt = dynamic_process_images_and_prompt(
                        media["video"][0],
                        conversation[0]["value"],
                        self.data_args,
                        max_tiles=self.data_args.video_max_tiles,
                    )
                    # For HighRes video training, we use <image> token instead of <vila/video>
                    conversation[0]["value"] = processed_prompt.replace("<vila/video>", "")
                else:
                    conversation[0]["value"] = conversation[0]["value"].replace("<vila/video>", "")
                    processed_images = _process_image(media["video"][0], self.data_args)
                    block_lengths = [1] * processed_images.size(0)
                    spatial_feature_block_lengths = block_lengths.copy()

            if "mask" in media:
                # find image_hw from instance
                # if "image_hw" in instance:
                #     image_hw = instance["image_hw"]
                # elif "height" in instance["image_info"] and "width" in instance["image_info"]:
                #     image_hw = (instance["image_info"]["height"], instance["image_info"]["width"])
                # else:
                #     raise KeyError("image_hw not found in instance")
                image_hw = original_image_sizes[0]

                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for mask")
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_masks = dynamic_process_masks(media["mask"], image_hw, self.data_args)
                else:
                    processed_masks = _process_mask(media["mask"], image_hw, self.data_args)

            if ("pointmap" in media) and ("box3d" in media) and (len(media["box3d"]) > 0):
                # pointmap+box3d --> video3dllm box convention
                # pointmap is in orginal world coordinate, for bbox extraction purpose
                # scannet have diff res for rgb/depth
                media["pointmap"] = check_and_resize_pointmaps(media["pointmap"], media["image"])

                if self.enable_dynamic_res_s2:
                    raise NotImplementedError
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs_world = dynamic_process_xyzs(media["pointmap"], self.data_args)
                else:
                    processed_xyzs_world = _process_xyz(media["pointmap"], self.data_args)

                processed_masks = []
                for per_frame_xyzs in processed_xyzs_world:
                    per_frame_masks = []
                    for box in media["box3d"]:
                        min_xyz = torch.tensor(box[:3]) - (torch.tensor(box[3:]) / 2)
                        max_xyz = torch.tensor(box[:3]) + (torch.tensor(box[3:]) / 2)
                        cur_object_patch = torch.all(
                            (min_xyz <= per_frame_xyzs) & (per_frame_xyzs <= max_xyz), dim=-1
                        )  # [H, W]

                        # Randomly decide whether to convert to a bounding box mask (50% chance)
                        if cur_object_patch.any() and random.random() < 0.5:
                            indices = torch.nonzero(cur_object_patch, as_tuple=False)
                            min_idx = indices.min(dim=0).values
                            max_idx = indices.max(dim=0).values

                            bbox_mask = torch.zeros_like(cur_object_patch)
                            bbox_mask[min_idx[0] : max_idx[0] + 1, min_idx[1] : max_idx[1] + 1] = 1

                            per_frame_masks.append(bbox_mask)
                        else:
                            per_frame_masks.append(cur_object_patch)

                    processed_masks_per_image = torch.stack(per_frame_masks, dim=0)
                    processed_masks.append(processed_masks_per_image)

                # Post-processing: for each object, randomly select one non-zero mask per frame and zero out the rest
                if random.random() < 0.5:
                    num_frames = len(processed_masks)
                    num_objects = len(media["box3d"])
                    for obj_idx in range(num_objects):
                        mask_areas = [(t, processed_masks[t][obj_idx].sum().item()) for t in range(num_frames)]
                        nonzero_frames = sorted(
                            [t for t, area in mask_areas if area > 0], key=lambda x: -mask_areas[x][1]
                        )
                        # nonzero_frames = [t for t in range(num_frames) if processed_masks[t][obj_idx].any()]
                        if len(nonzero_frames) > 0:
                            # Select from the top three frames (or fewer if less than 3 available)
                            # selected_frame = random.choice(nonzero_frames)
                            top_frames = nonzero_frames[: min(3, len(nonzero_frames))]
                            selected_frame = random.choice(top_frames)
                            for t in range(num_frames):
                                if t != selected_frame:
                                    processed_masks[t][obj_idx] = torch.zeros_like(processed_masks[t][obj_idx])

            if ("obox3dmask" in media) and (len(media["obox3dmask"]) > 0):
                # obox3dmask --> embodiedscan oriented bbox convention
                processed_masks = media["obox3dmask"]
                num_frames = len(media["obox3dmask"])
                num_objects = len(media["obox3dmask"][0])
                for obj_idx in range(num_objects):
                    mask_areas = [(t, processed_masks[t][obj_idx].sum().item()) for t in range(num_frames)]
                    nonzero_frames = sorted([t for t, area in mask_areas if area > 0], key=lambda x: -mask_areas[x][1])
                    # nonzero_frames = [t for t in range(num_frames) if processed_masks[t][obj_idx].any()]
                    if len(nonzero_frames) > 0:
                        # Select from the top three frames (or fewer if less than 3 available)
                        # selected_frame = random.choice(nonzero_frames)
                        top_frames = nonzero_frames[: min(3, len(nonzero_frames))]
                        selected_frame = random.choice(top_frames)
                        for t in range(num_frames):
                            if t != selected_frame:
                                processed_masks[t][obj_idx] = torch.zeros_like(processed_masks[t][obj_idx])

                        if random.random() < 0.5:
                            # Convert the selected frame mask into a box mask
                            mask = processed_masks[selected_frame][obj_idx]
                            y_indices, x_indices = torch.where(mask > 0)

                            if len(y_indices) > 0 and len(x_indices) > 0:
                                ymin, ymax = y_indices.min().item(), y_indices.max().item()
                                xmin, xmax = x_indices.min().item(), x_indices.max().item()

                                box_mask = torch.zeros_like(mask)
                                box_mask[ymin : ymax + 1, xmin : xmax + 1] = 1  # Fill the bounding box
                                processed_masks[selected_frame][obj_idx] = box_mask

                if self.enable_dynamic_res_s2 or self.enable_dynamic_res:
                    raise NotImplementedError
                target_size = (
                    self.data_args.image_processor.size["height"],
                    self.data_args.image_processor.size["width"],
                )
                processed_masks = [
                    F.interpolate(mask.unsqueeze(1), size=target_size, mode="nearest").squeeze(1)
                    for mask in processed_masks
                ]

            if "pointmap" in media:
                block_lengths = [np.sum(block_lengths)]

            if "vggt_feature" in media and self.data_args.enable_vggt_feature:
                if self.enable_dynamic_res_s2:
                    raise NotImplementedError("Dynamic res s2 not implemented for vggt_feature")
                else:
                    # NOTE(anchiehc): supporting both dynamic res and resize
                    # prepend `None`` based on block_lengths, only last block (thumbnail) is not None
                    if self.data_args.feature_type == "pi3":
                        # assert len(media["vggt_feature"]) == len(spatial_feature_block_lengths), f"vggt_feature: {len(media['vggt_feature'])}, spatial_feature_block_lengths: {len(spatial_feature_block_lengths)}"
                        # assert len(media["vggt_feature"]) == len(media["image"]), f"vggt_feature: {len(media['vggt_feature'])}, image: {len(media['image'])}"
                        assert len(media["vggt_feature"]) == processed_images.size(0), f"vggt_feature: {len(media['vggt_feature'])}, image: {processed_images.size(0)}"
                        processed_vggt_features = []
                        block_idx = 0

                        for image_idx in range(processed_images.size(0)):
                            vggt_feature = media["vggt_feature"][image_idx]
                            vggt_feature = vggt_feature.view(1, -1, 1024+512)
                            processed_vggt_features.append(vggt_feature)

                    elif self.data_args.feature_type == "vggt_16f" or self.data_args.feature_type == "vggt_32f":
                        assert len(media["vggt_feature"]) == processed_images.size(0), f"vggt_feature: {len(media['vggt_feature'])}, image: {processed_images.size(0)}"
                        processed_vggt_features = []
                        block_idx = 0
                        for image_idx in range(processed_images.size(0)):
                            vggt_feature = media["vggt_feature"][image_idx]
                            processed_vggt_features.append(vggt_feature[None])
                    else:
                        assert len(media["vggt_feature"]) == np.sum(block_lengths), f"vggt_feature: {len(media['vggt_feature'])}, block_lengths: {np.sum(block_lengths)}"
                        processed_vggt_features = []
                        block_idx = 0
                        for image_idx, block_length in enumerate(block_lengths):
                            for _ in range(block_length):
                                # if block_idx == block_length - 1:
                                #     vggt_feature = torch.from_numpy(media["vggt_feature"][image_idx]) # [num_images, p_H, p_W, 2048]
                                #     vggt_feature = vggt_feature.permute(0, 3, 1, 2).contiguous()

                                #     S, D, p_H, p_W = vggt_feature.shape
                                #     vggt_feature = torch.nn.functional.adaptive_avg_pool2d(vggt_feature, (14, 14)).view(S, D, 14, 14)
                                #     vggt_feature = vggt_feature.view(S, D, 14 * 14).permute(0, 2, 1).contiguous()

                                #     processed_vggt_features.append(vggt_feature)
                                # else:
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

            # if self.data_args.enable_spatial_query:
            #     resized_images = [img.resize((448, 448)) for img in media["image"]]
            #     pi3_images = load_images_as_tensor_from_list(resized_images)
            #     data["pi3_images"] = pi3_images

            # Prepare "input_ids" and "labels" for training
            if self.system_prompt is not None:
                assert (
                    self.prepend_empty_system_prompt == False
                ), "system_prompt and prepend_empty_system_prompt cannot both be set"
                if isinstance(self.system_prompt, (list, tuple)):
                    sys_prompt = random.choice(self.system_prompt)
                else:
                    sys_prompt = self.system_prompt
                conversation = [{"from": "system", "value": sys_prompt}] + conversation

            data = preprocess_conversation(
                conversation,
                self.tokenizer,
                mm_use_bos_eos_tokens=self.mm_use_bos_eos_tokens,
                unified_audio_encoder=self.unified_audio_encoder,
                no_system_prompt=self.prepend_empty_system_prompt,
            )

            if self.enable_dynamic_res_s2 and ("image" in media or "video" in media):
                data["block_sizes"] = block_sizes

            if "image" in media or "video" in media:
                num_images = processed_images.size(0)
                data["block_lengths"] = [block_lengths]
                data["spatial_feature_block_lengths"] = [spatial_feature_block_lengths]
            else:
                data["block_lengths"] = [[0]]
                data["spatial_feature_block_lengths"] = [[]]
                num_images = 0

            # if "depth" in media:
            #     data["depth"] = processed_depths

            if "points" in media or "depth" in media:
                data["points"] = processed_xyzs
                assert processed_xyzs.size(0) == processed_images.size(0), f"points: {processed_xyzs.shape}, image: {processed_images.shape}"
            else:
                data["points"] = [None] * num_images

            if "image" in media or "video" in media:
                data["image"] = processed_images
                if "image" in media:
                    data["original_image_sizes"] = original_image_sizes

                if self.data_args.enable_perception_loss:
                    data["perception_image"] = processed_perception_images
                    assert processed_perception_images.size(0) == processed_images.size(0), f"perception_image: {processed_perception_images.shape}, image: {processed_images.shape}"

            # if "video" in media:
            #     if (
            #         self.enable_dynamic_res_s2 == True or self.enable_dynamic_res == True
            #     ) and self.data_args.video_max_tiles > 1:
            #         # HighRes video training
            #         data["image"] = processed_images
            #     else:
            #         data["video"] = processed_images

            if self.data_args.enable_vggt_feature:
                if self.data_args.feature_type == "pi3":
                    if "vggt_feature" in media:
                        data["vggt_feature"] = processed_vggt_features

                        assert len(data["vggt_feature"]) == processed_images.size(0), f"vggt_feature: {len(data['vggt_feature'])}, image: {processed_images.size(0)}"
                    else:
                        data["vggt_feature"] = [None] * num_images
                else:
                    if "vggt_feature" in media:
                        data["vggt_feature"] = processed_vggt_features
                        assert len(data["vggt_feature"]) == num_images
                    else:
                        data["vggt_feature"] = [None] * num_images

            if "mask" in media:
                data["mask"] = processed_masks
                assert len(data["mask"]) == len(data["image"]), f"mask: {len(data['mask'])}, image: {len(data['image'])}"
            else:
                data["mask"] = [None] * num_images  # handle multi image inputs

            if ("box3d" in media) and (len(media["box3d"]) > 0):
                data["mask"] = processed_masks
                assert len(data["mask"]) == len(data["image"])

            if ("obox3dmask" in media) and (len(media["obox3dmask"]) > 0):
                data["mask"] = processed_masks
                assert len(data["mask"]) == len(data["image"])

        except Exception as e:
            if not self.resample_on_failure:
                raise e
            else:
                # logger.exception(f"Error processing instance '{instance}': '{e}'. Resampling.")
                return self.__getitem__(random.randint(0, len(self.instances) - 1))

        return data

    def __len__(self) -> int:
        return len(self.instances)
