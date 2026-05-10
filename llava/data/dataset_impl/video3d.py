import copy
import glob
import os
import random
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

from llava.constants import DEFAULT_IMAGE_TOKEN
from llava.data.base import BaseDataset
from llava.media import Box3D, Image, OBox3DMask, PointMap, VGGTFeature, Depth, Points
from llava.utils import io, make_list
from llava.utils.video_utils import VideoProcessor

__all__ = ["Video3dDataset"]


def project_3d_box_to_2d_batch(
    obb_corners,
    intrinsic: np.ndarray,
    extrinsics: np.ndarray,
    image_size: tuple,
) -> np.ndarray:
    """Project a 3D bounding box onto a 2D plane for a batch of extrinsics to create a batch of masks."""

    num_tiles = extrinsics.shape[0]
    h, w = image_size
    num_obj = len(obb_corners)
    masks = np.zeros((num_tiles, num_obj, h, w), dtype=np.uint8)  # additional dim for num_mask

    for obj_idx, obj in enumerate(obb_corners):

        corners = np.asarray(obj)
        corners = corners[[0, 1, 7, 2, 3, 6, 4, 5]]

        # Convert to homogeneous coordinates
        corners_homogeneous = np.concatenate([corners, np.ones((corners.shape[0], 1))], axis=1)

        # Define box faces for polygon filling
        box_faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [3, 2, 6, 7], [0, 3, 7, 4], [1, 2, 6, 5]]

        for tile_idx in range(num_tiles):
            mask = np.zeros(image_size, dtype=np.uint8)
            extrinsic_w2c = np.linalg.inv(extrinsics[tile_idx])  # World-to-camera transformation

            # Get the camera position in world coordinates
            camera_position_world = extrinsics[tile_idx][:3, 3]  # Extract translation (camera position)

            # Check if the camera is inside the 3D bounding box
            min_corner = np.min(corners, axis=0)
            max_corner = np.max(corners, axis=0)

            if np.all(camera_position_world >= min_corner) and np.all(camera_position_world <= max_corner):
                continue  # Skip rendering if camera is inside the box

            # Transform corners to camera coordinates
            corners_camera = (extrinsic_w2c @ corners_homogeneous.T).T

            # Check how many corners are in front of the camera (positive depth)
            visible_corners = corners_camera[:, 2] > 1e-6  # Small epsilon to prevent numerical instability
            num_visible_corners = np.sum(visible_corners)

            if num_visible_corners < 8:
                continue  # Skip rendering if fewer than 3 corners are visible

            # Filter out points behind the camera (negative depth)
            valid_mask = corners_camera[:, 2] > 1e-6  # Small epsilon to prevent numerical instability
            if not np.any(valid_mask):
                continue  # Skip if all points are behind the camera

            # Project valid corners onto the image plane
            corners_2d = (intrinsic @ corners_camera[:, :3].T).T
            corners_2d = corners_2d[:, :2] / np.abs(corners_2d[:, 2:3])  # Normalize by abs depth

            # Round to nearest integer BEFORE clipping
            corners_2d = np.round(corners_2d).astype(np.int32)

            # Count how many visible corners are inside bounds
            in_bounds_x = (0 <= corners_2d[:, 0]) & (corners_2d[:, 0] < w)
            in_bounds_y = (0 <= corners_2d[:, 1]) & (corners_2d[:, 1] < h)
            in_bounds = in_bounds_x & in_bounds_y

            num_in_bounds = np.sum(in_bounds & visible_corners)

            # Skip if fewer than 3 visible corners are inside bounds
            if num_in_bounds < 3:
                continue

            # Clip projected points to image bounds
            corners_2d[:, 0] = np.clip(corners_2d[:, 0], 0, w - 1)
            corners_2d[:, 1] = np.clip(corners_2d[:, 1], 0, h - 1)

            # Fill each face in the mask
            for face in box_faces:
                face_points = corners_2d[face].astype(np.int32)
                cv2.fillPoly(mask, [face_points], 1)

            masks[tile_idx][obj_idx] = mask

    return masks


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


def _scan2cap_question_modifier(text: str) -> str:
    text = text.replace("<coord>", "<mask>")
    return text.strip()


def _multi3drefer_question_modifier(text: str, num_proposals: int) -> str:
    text = text.replace(
        "Identify the object according to the following description.",
        f"Identify the object from {'<mask>'*num_proposals} according to the following description.",
    )
    return text.strip()


def _multi3drefer_answer_modifier(gt_indices):
    if len(gt_indices) == 0:
        return "No object found."
    else:
        return ", ".join([f"Region [{idx}]" for idx in sorted(gt_indices)])


class Video3dDataset(BaseDataset):
    def __init__(
        self, data_path: str, media_dir: Optional[str] = None, is_video=False, append_pe=False, prepend_frame_index=False, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.instances = io.load(self.data_path)
        global_batch_size = kwargs["global_batch_size"]
        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False
        self.enable_vggt_feature = self.data_args.enable_vggt_feature
        self.enable_depth = self.data_args.enable_depth
        self.enable_points = self.data_args.enable_points
        self.enable_points_align = self.data_args.enable_points_align
        self.prepend_frame_index = prepend_frame_index

        self.video_processor = VideoProcessor(
            self.media_dir,
            voxel_size=0.1,
            min_xyz_range=[-15, -15, -5],
            max_xyz_range=[15, 15, 5],
            frame_sampling_strategy="uniform",
            enable_feature_3d=self.enable_vggt_feature,
            enable_depth=self.enable_depth,
            enable_points=self.enable_points,
            enable_points_align=self.enable_points_align,
            ablate_pi_points=self.data_args.ablate_pi_points,
        )

        residual = global_batch_size - len(self.instances) % global_batch_size
        if residual != global_batch_size:
            if global_batch_size // len(self.instances) >= 2:
                self.instances = self.instances * (global_batch_size // len(self.instances))
                residual = global_batch_size - len(self.instances) % global_batch_size
            selected_elements = random.sample(range(len(self.instances)), residual)
            additional_instance = [self.instances[i] for i in selected_elements]
            self.instances.extend(additional_instance)

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        messages = copy.deepcopy(instance["conversations"])

        if instance.get("frame_indices", None) is not None:

            video_dict = self.video_processor.process_3d_video(
                instance["video"],
                force_sample=True,
                frames_upbound=self.data_args.num_video_frames,
                frame_indices=instance["frame_indices"],
            )

        else:

            video_dict = self.video_processor.process_3d_video(
                instance["video"],
                force_sample=True,
                frames_upbound=self.data_args.num_video_frames,
            )

        # Extract media from the instance
        medias = []
        for image_path in video_dict["frame_files"]:
            medias.append(Image(image_path))

        for world_coord in video_dict["world_coords"]:
            medias.append(PointMap(world_coord))

        if self.enable_depth and video_dict["depth_paths"] is not None:
            for depth_path in video_dict["depth_paths"]:
                medias.append(Depth(depth_path))

        # NOTE(rvila): supporting vggt feature distillation
        """
        if self.data_args.enable_vggt_feature and video_dict["feature_3d_path"] is not None:
            medias.append(VGGTFeature(video_dict["feature_3d_path"]))
        """

        if self.data_args.ablate_pi_points and video_dict["points_path"] is not None:
            medias.append(Points(video_dict["points_path"]))
            print(f"Using pi3 points for video3d dataset!")
        # if self.enable_points:
        else:
            print(f"Using world coords for video3d dataset!")
            medias.append(Points(video_dict["world_coords_norm"]))

        # Remove media tokens from messages
        for message in messages:
            message["value"] = _remove_media_tokens(message["value"])

        if instance.get("metadata", {}).get("dataset", None) in ["scan2cap"]:
            messages[0]["value"] = _scan2cap_question_modifier(messages[0]["value"])
            box3ds = [instance["box_input"]]

        # elif instance.get("metadata", {}).get("dataset", None) in ["multi3drefer", "scanrefer"]:
        #     if isinstance(instance["metadata"]["object_id"], list):
        #         gt_indices = instance["metadata"]["object_id"]
        #     else:
        #         gt_indices = [int(instance["metadata"]["object_id"])]

        #     indices = list(range(len(video_dict["objects"])))
        #     random.shuffle(indices)
        #     box3ds = [video_dict["objects"][i] for i in indices]
        #     new_gt_indices = [indices.index(i) for i in gt_indices]

        #     messages[0]["value"] = _multi3drefer_question_modifier(messages[0]["value"], len(video_dict["objects"]))
        #     messages[1]["value"] = _multi3drefer_answer_modifier(new_gt_indices)

        else:
            box3ds = []

        for box3d in box3ds:
            medias.append(Box3D(box3d))

        if instance.get("dataset", None) in ["region_vg", "region_spatial"]:
            obb_corners = instance["obb_corners"]
            image_size = instance["image_hw"]
            processed_masks = project_3d_box_to_2d_batch(
                obb_corners, video_dict["image_intrinsic"], video_dict["poses"], image_size
            )
            processed_masks = [torch.tensor(_mask) for _mask in processed_masks]
            for _mask in processed_masks:
                medias.append(OBox3DMask(_mask))

        # Add media to the beginning of the first message
        messages[0]["value"] = medias + [messages[0]["value"]]
        return messages
