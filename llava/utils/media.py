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

import glob
import os
import tempfile
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import PIL
import PIL.Image
import torch
import requests
import pickle, zstandard as zstd
from transformers import PretrainedConfig

from llava.constants import MEDIA_TOKENS, MEDIA_TOKENS_RESERVED
from llava.media import Image, Video, VGGTFeature, Mask, PointMap, Box3D, OBox3DMask, Depth, Points
from llava.utils import make_list
from llava.utils.logging import logger

__all__ = ["extract_media"]

def load_pklzst(path):
    with open(path, "rb") as f:
        dctx = zstd.ZstdDecompressor()
        data = dctx.decompress(f.read())
    obj = pickle.loads(data)
    return obj


def _extract_vggt(vggt: VGGTFeature) -> np.ndarray:
    if vggt.path.endswith(".pkl.zst"):
        vggt_data = load_pklzst(vggt.path)
        # merged_feature = torch.cat([vggt_data["point_feature"], vggt_data["camera_feature"]], dim=-1)
        merged_feature = vggt_data["hidden"]

    else:
        # raise ValueError(f"npz style vggt is not supported anymore: {vggt.path}")
        vggt_data = np.load(vggt.path)
        point_feature = torch.from_numpy(vggt_data["point_feature"])
        camera_feature = torch.from_numpy(vggt_data["camera_feature"])
        merged_feature = torch.cat([point_feature, camera_feature], dim=-1)

    return merged_feature

def _extract_points(points: Points) -> torch.Tensor:
    if isinstance(points.path, list):
        return np.stack(points.path, axis=0)
    if points.path.endswith(".pkl.zst"):
        points_data = load_pklzst(points.path)
        # print("points_data['world_points'].shape:", points_data["world_points"].shape)
        if "confidences" in points_data and False:
            world_points = points_data["world_points"].float().numpy()
            confidences = points_data["confidences"].float().numpy()
            combined = np.concatenate([world_points, confidences], axis=-1)
            # print(f"combined.shape: {combined.shape}")
            return combined
        else:
            return points_data["world_points"].float().numpy()
    else:
        raise ValueError(f"Unsupported points file type: {points.path}")

def _extract_image(image: Union[Image, PIL.Image.Image]) -> PIL.Image.Image:
    if isinstance(image, PIL.Image.Image):
        return image

    if isinstance(image.path, PIL.Image.Image):
        if image.K is not None:
            fx, fy, cx, cy = image.K[0][0], image.K[1][1], image.K[0][2], image.K[1][2]
            # resize the image to new scale W'=1000/fx*W and H'=1000/fy*H
            new_width = int(1000 / fx * image.path.width)
            new_height = int(1000 / fy * image.path.height)
            print("fx, fy, cx, cy: ", fx, fy, cx, cy, "Based on K resizing the image from width, height: ", image.path.width, image.path.height, "to new_width, new_height: ", new_width, new_height)
            rt_image = image.path.resize((new_width, new_height), PIL.Image.BILINEAR)
        else:
            rt_image = image.path
        return rt_image

    if isinstance(image, Image):
        if image.path.startswith("http://") or image.path.startswith("https://"):
            image = PIL.Image.open(requests.get(image.path, stream=True).raw)
        else:
            pil_image = PIL.Image.open(image.path)
            if image.K is not None:
                fx, fy, cx, cy = image.K[0][0], image.K[1][1], image.K[0][2], image.K[1][2]
                # resize the image to new scale W'=1000/fx*W and H'=1000/fy*H
                new_width = int(1000/fx*pil_image.width)
                new_height = int(1000/fy*pil_image.height)
                print("fx, fy, cx, cy: ", fx, fy, cx, cy, "Based on K resizing the image from width, height: ", pil_image.width, pil_image.height, "to new_width, new_height: ", new_width, new_height)
                pil_image = pil_image.resize((new_width, new_height), PIL.Image.BILINEAR)
            image = pil_image

    return image

# def _extract_depth(image: Union[Image, PIL.Image.Image]) -> PIL.Image.Image:
#     if isinstance(image, Depth):
#         if image.path.startswith("http://") or image.path.startswith("https://"):
#             depth_img = PIL.Image.open(requests.get(image.path, stream=True).raw).convert("L")
#         else:
#             depth_img = PIL.Image.open(image.path).convert("L")
#         rgb_img = depth_img.convert("RGB")
#     return rgb_img

def _extract_depth(depth: Union[Depth, PIL.Image.Image]) -> np.ndarray:
    # sample: /lustre/fs12/portfolios/nvr/users/xiaolwang/project/SVILA/Aero/data/v0/llava_1_5_mm_align/depth/GCC_train_001666330.png
    if isinstance(depth, Depth):
        if depth.path.startswith("http://") or depth.path.startswith("https://"):
            depth = PIL.Image.open(requests.get(depth.path, stream=True).raw)
        else:
            depth = PIL.Image.open(depth.path)
    return depth

def _load_video_bytesio(video_bytesio: BytesIO, *, num_frames: int) -> List[PIL.Image.Image]:
    with tempfile.NamedTemporaryFile(delete=True, suffix=".mp4") as temp_video:
        temp_video.write(video_bytesio.read())
        temp_video_name = temp_video.name
        return _load_video(temp_video_name, num_frames=num_frames)


def _load_video(video_path: str, *, num_frames: int) -> List[PIL.Image.Image]:
    # Load video frames from a directory
    if os.path.isdir(video_path):
        frame_paths = sorted(glob.glob(os.path.join(video_path, "*")))
        indices = np.round(np.linspace(0, len(frame_paths) - 1, num_frames)).astype(int)
        return [PIL.Image.open(frame_paths[index]) for index in indices]

    # Load video frames from a video file
    vidcap = cv2.VideoCapture(video_path)

    # Find the last frame as frame count might not be accurate
    frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    while frame_count > 0:
        vidcap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        if vidcap.grab():
            break
        frame_count -= 1
    else:
        raise ValueError(f"Video '{video_path}' has no frames.")

    # Extract frames uniformly
    indices = np.round(np.linspace(0, frame_count - 1, num_frames)).astype(int)
    frames = {}
    for index in indices:
        if index in frames:
            continue
        vidcap.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = vidcap.read()
        if not success:
            logger.warning(f"Failed to read frame {index} from video '{video_path}'. Skipped.")
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames[index] = PIL.Image.fromarray(frame)
    return [frames[index] for index in indices if index in frames]


def _extract_video(video: Video, config: PretrainedConfig) -> List[PIL.Image.Image]:
    num_frames = config.num_video_frames
    if getattr(config, "fps") != 0:
        logger.warning("Extracting frames from video with specified FPS is not supported yet. Ignored.")
    if isinstance(video.path, BytesIO):
        frames = _load_video_bytesio(video.path, num_frames=num_frames)
    else:
        frames = _load_video(video.path, num_frames=num_frames)
    return frames


def extract_media(
    messages: List[Dict[str, Any]],
    config: Optional[PretrainedConfig] = None,
    draft: bool = False,
    append_cot_prefix: bool = False,
) -> Dict[str, List[Any]]:
    media = defaultdict(list)
    for message in messages:
        text = ""
        for part in make_list(message["value"]):
            if isinstance(part, str):
                for token in MEDIA_TOKENS.values():
                    # NOTE(rvila): keep <mask> tokens in the text
                    if token in part and token not in MEDIA_TOKENS_RESERVED.values():
                        logger.warning(f"Media token '{token}' found in text: '{part}'. Removed.")
                        part = part.replace(token, "").strip()
                if append_cot_prefix:
                    QUESTION_PREFIX = "Respond to the following question by first grounding the relevant objects in the image and then the final answer. Show your grounding in <think> tags and the final answer in <answer> tags. In your grounded reasoning, whenever you reference an object, include its 2D bounding box or points inside <box> tags using the format: <box>**Image-X**[x1,y1,x2,y2]</box> for boxes or <box>**Image-X**(x1,y1)</box> for points. Image-X (e.g., Image-1, Image-2) identifies the source image, [x1,y1,x2,y2] are the top-left and bottom-right normalized pixel coordinates, (x1,y1) are the normalized pixel coordinates of the point.\n Question: "
                    # QUESTION_PREFIX = 'Respond to the following question by first providing your step-by-step reasoning and then the final answer. Show your reasoning in <think> tags and the final answer in <answer> tags. In your reasoning, whenever you reference an object, include its 2D bounding box or points inside <box> tags using the format: <box>**Image-X**[x1,y1,x2,y2]</box> or <box>**Image-X**(x1,y1)</box> where Image-X (e.g., Image-1, Image-2) identifies the source image, [x1,y1,x2,y2] are the top-left and bottom-right normalized pixel coordinates, (x1,y1) are the normalized pixel coordinates of the point.\n'
                    part = QUESTION_PREFIX + part
                text += part
            elif isinstance(part, (Image, PIL.Image.Image)):
                if draft:
                    media["image"].append(part)
                else:
                    media["image"].append(_extract_image(part))
                text += MEDIA_TOKENS["image"]
            elif isinstance(part, Depth):
                try:
                    if draft:
                        media["depth"].append(part)
                    else:
                        media["depth"].append(_extract_depth(part))
                    # text += f"{MEDIA_TOKENS['depth']}\n"
                except Exception as e:
                    logger.warning(f"Failed to extract depth from {part.path}, error: {e}. Skipped.")
                    continue
            elif isinstance(part, Points):
                if draft:
                    media["points"].append(part)
                else:
                    try:
                        points = _extract_points(part)
                        for i in range(points.shape[0]):
                            media["points"].append(points[i])
                    except Exception as e:
                        logger.warning(f"Failed to extract points from {part.path}, error: {e}. Skipped.")
                        continue
            elif isinstance(part, Video):
                if draft:
                    media["video"].append(part)
                else:
                    # media["video"].append(_extract_video(part, config))
                    frames = _extract_video(part, config)
                    for frame in frames:
                        media["image"].append(frame)
                # text += MEDIA_TOKENS["video"]
                text += MEDIA_TOKENS["image"] * (config.num_video_frames)
            elif isinstance(part, Mask):
                if draft:
                    media["mask"].append(part)
                else:
                    # NOTE(anjie): mask already extracted and stored inside json, no need to extract here
                    media["mask"].append(part)
            elif isinstance(part, PointMap):
                if draft:
                    media["pointmap"].append(part)
                else:
                    media["pointmap"].append(part.content)
            elif isinstance(part, Box3D):
                if draft:
                    media["box3d"].append(part)
                else:
                    media["box3d"].append(part.content)
            elif isinstance(part, OBox3DMask):
                if draft:
                    media["obox3dmask"].append(part)
                else:
                    media["obox3dmask"].append(part.content)
            elif isinstance(part, VGGTFeature):
                if draft:
                    media["vggt_feature"].append(part)
                else:
                    try:
                        vggt_feature = _extract_vggt(part)
                        for i in range(vggt_feature.shape[0]):
                            media["vggt_feature"].append(vggt_feature[i][None])
                    except Exception as e:
                        logger.warning(f"Failed to extract VGGT feature from {part.path}, error: {e}. Skipped.")
                        continue
            else:
                raise ValueError(f"Unsupported prompt part type: {type(part)}")
        message["value"] = text
    return media
