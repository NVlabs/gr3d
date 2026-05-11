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

import copy
import json
import os
import pickle
import random
import time

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers.image_utils import to_numpy_array


def _to_homo(X):  # (N,3) -> (N,4)
    return np.concatenate([X, np.ones((X.shape[0], 1), dtype=X.dtype)], axis=1)

def _from_homo(Xh):  # (N,4) -> (N,3)
    w = Xh[:, 3:4]
    return Xh[:, :3] / np.clip(w, 1e-12, None)

def _is_identity(M, tol=1e-4):
    return np.allclose(M, np.eye(4, dtype=M.dtype), atol=tol)

def align_to_first_view(points_all, cameras_all):
    """
    points_all: (F, H, W, 3) numpy array OR list of (H, W, 3) arrays
    cameras_all: (F, 4, 4) numpy array of 4x4 poses
    Returns:
      points_new: same shape as points_all, but all points transformed so cam0 is identity
      cameras_new: (F, 4, 4) poses w.r.t. new world where cam0 ≈ I
    """
    # Normalize container types
    is_list = isinstance(points_all, list)
    if not is_list:
        F = points_all.shape[0]
        pts_list = [points_all[i] for i in range(F)]
    else:
        F = len(points_all)
        pts_list = points_all

    cams = np.asarray(cameras_all)  # (F,4,4)
    assert cams.shape[1:] == (4, 4), "Camera poses must be 4x4 matrices"

    T0 = cams[0]
    T0_inv = np.linalg.inv(T0)

    # Option A (typical when camera poses are cam->world, i.e., T_wc):
    # New world = inv(T0) * old; P' = inv(T0) * P;  T'_i = inv(T0) * T_i
    cams_A = np.einsum('ab,fbc->fac', T0_inv, cams)      # (F,4,4)
    # Option B (typical when camera poses are world->cam, i.e., T_cw):
    # New world = old * inv(T0); P' = P * inv(T0);  T'_i = T_i * inv(T0)
    cams_B = np.einsum('fab,bc->fac', cams, T0_inv)      # (F,4,4)

    use_A = _is_identity(cams_A[0]) and not _is_identity(cams_B[0])
    use_B = _is_identity(cams_B[0]) and not _is_identity(cams_A[0])

    if not (use_A or use_B):
        # If both/neither are identity (due to numerical conventions), pick the one closest to I
        errA = np.linalg.norm(cams_A[0] - np.eye(4))
        errB = np.linalg.norm(cams_B[0] - np.eye(4))
        use_A = errA <= errB

    if use_A:
        cams_new = cams_A
        # Transform points: P' = inv(T0) * P (treat points as world points)
        T = T0_inv
        def transform_points(P):
            Ph = _to_homo(P.reshape(-1, 3))           # (N,4)
            P2 = (T @ Ph.T).T                          # (N,4)
            return _from_homo(P2).reshape(P.shape)     # (H,W,3)
    else:
        cams_new = cams_B
        # Transform points: P' = P * inv(T0)  (right-multiply in homogeneous form)
        T = T0_inv
        def transform_points(P):
            Ph = _to_homo(P.reshape(-1, 3))           # (N,4)
            P2 = (Ph @ T.T)                            # (N,4)
            return _from_homo(P2).reshape(P.shape)     # (H,W,3)

    pts_new = [transform_points(P) for P in pts_list]

    if not is_list:
        pts_new = np.stack(pts_new, axis=0)

    return pts_new, cams_new

def convert_from_uvd(u, v, d, intr, pose):
    # extr = np.linalg.inv(pose)

    fx = intr[0, 0]
    fy = intr[1, 1]
    cx = intr[0, 2]
    cy = intr[1, 2]
    depth_scale = 1000

    z = d / depth_scale
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    world = pose @ np.array([x, y, z, 1])
    return world[:3] / world[3]


def load_matrix_from_txt(path, shape=(4, 4)):
    with open(path) as f:
        txt = f.readlines()
    txt = "".join(txt).replace("\n", " ")
    matrix = [float(v) for v in txt.split()]
    return np.array(matrix).reshape(shape)


def unproject(intrinsics, poses, depths, depth_scale):
    """
    intrinsics: (V, 4, 4)
    poses: (V, 4, 4)
    depths: (V, H, W)
    """
    V, H, W = depths.shape
    y = torch.arange(0, H).to(depths.device)
    x = torch.arange(0, W).to(depths.device)
    y, x = torch.meshgrid(y, x)

    x = x.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)
    y = y.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)

    fx = intrinsics[:, 0, 0].unsqueeze(-1).repeat(1, H * W)
    fy = intrinsics[:, 1, 1].unsqueeze(-1).repeat(1, H * W)
    cx = intrinsics[:, 0, 2].unsqueeze(-1).repeat(1, H * W)
    cy = intrinsics[:, 1, 2].unsqueeze(-1).repeat(1, H * W)

    z = depths.view(V, H * W) / depth_scale  # (V, H*W)
    x = (x - cx) * z / fx
    y = (y - cy) * z / fy
    cam_coords = torch.stack([x, y, z, torch.ones_like(x)], -1)  # (V, H*W, 4)

    world_coords = (poses @ cam_coords.permute(0, 2, 1)).permute(0, 2, 1)  # (V, H*W, 4)
    world_coords = world_coords[..., :3] / world_coords[..., 3].unsqueeze(-1)  # (V, H*W, 3)
    world_coords = world_coords.view(V, H, W, 3)

    return world_coords


def unproject_camera_coords(intrinsics, depths, depth_scale):
    """
    intrinsics: (V, 4, 4)
    depths: (V, H, W)
    """
    V, H, W = depths.shape
    y = torch.arange(0, H).to(depths.device)
    x = torch.arange(0, W).to(depths.device)
    y, x = torch.meshgrid(y, x)

    x = x.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)
    y = y.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)

    fx = intrinsics[:, 0, 0].unsqueeze(-1).repeat(1, H * W)
    fy = intrinsics[:, 1, 1].unsqueeze(-1).repeat(1, H * W)
    cx = intrinsics[:, 0, 2].unsqueeze(-1).repeat(1, H * W)
    cy = intrinsics[:, 1, 2].unsqueeze(-1).repeat(1, H * W)

    z = depths.view(V, H * W) / depth_scale  # (V, H*W)
    x = (x - cx) * z / fx
    y = (y - cy) * z / fy
    cam_coords = torch.stack([x, y, z], -1)  # (V, H*W, 3)
    cam_coords = cam_coords.view(V, H, W, 3)

    return cam_coords


class VideoProcessor:
    def __init__(
        self,
        video_folder,
        voxel_size=None,
        min_xyz_range=None,
        max_xyz_range=None,
        frame_sampling_strategy="uniform",
        val_box_type="pred",
        split="all",
        enable_feature_3d=False,
        enable_depth=False,
        enable_points=False,
        enable_points_align=True,
        enable_incorrect_rotation=False,
        ablate_pi_points=False,
    ):
        self.video_folder = video_folder
        self.frame_folder = os.path.join(video_folder, "data")
        self.annotation_dir = os.path.join(video_folder, "embodiedscan")
        self.voxel_size = voxel_size
        self.min_xyz_range = torch.tensor(min_xyz_range) if min_xyz_range is not None else None
        self.max_xyz_range = torch.tensor(max_xyz_range) if max_xyz_range is not None else None
        self.frame_sampling_strategy = frame_sampling_strategy
        self.enable_feature_3d = enable_feature_3d
        self.enable_depth = enable_depth
        self.enable_points = enable_points
        self.enable_points_align = enable_points_align
        self.enable_incorrect_rotation = enable_incorrect_rotation
        self.ablate_pi_points = ablate_pi_points
        self.scene = {}
        self.feature_3d = {}
        print(f"============frame sampling strategy: {self.frame_sampling_strategy}=============")

        if split == "all":
            split = ["train", "val", "test"]
        else:
            split = [split]

        for split_name in split:
            with open(os.path.join(self.annotation_dir, f"embodiedscan_infos_{split_name}.pkl"), "rb") as f:
                data = pickle.load(f)["data_list"]
                for item in data:
                    self.scene[item["sample_idx"]] = item
                    # item["sample_idx"]: "scannet/scene0415_00"
                    # if item["sample_idx"].startswith("scannet"):
                    #     self.scene[item["sample_idx"]] = item

        self.scan2obj = {}

        for split_name in split:
            box_type = "gt" if split_name == "train" else val_box_type
            filename = os.path.join(self.video_folder, "metadata", f"scannet_{split_name}_{box_type}_box.json")
            with open(filename) as f:
                data = json.load(f)
                self.scan2obj.update(data)

        if "mc" in self.frame_sampling_strategy:
            sampling_file = os.path.join(self.video_folder, "metadata", "scannet_select_frames.json")
            self.mc_sampling_files = {}
            with open(sampling_file) as f:
                data = json.load(f)
                for dd in data:
                    self.mc_sampling_files[dd["video_id"]] = dd

            with open("data/metadata/pcd_discrete_0.1.pkl", "rb") as f:
                pc_data = pickle.load(f)
            self.pc_min = {}
            self.pc_max = {}
            for scene_id in pc_data:
                pc_points = pc_data[scene_id]
                min_xyz = [1000, 1000, 1000]
                max_xyz = [-1000, -1000, -1000]
                for data in pc_points:
                    min_xyz = [min(v1, v2) for v1, v2 in zip(min_xyz, data)]
                    max_xyz = [max(v1, v2) for v1, v2 in zip(max_xyz, data)]
                self.pc_min[scene_id] = torch.Tensor(min_xyz) / 10
                self.pc_max[scene_id] = torch.Tensor(max_xyz) / 10

    def sample_frame_files(
        self,
        video_id: str,
        force_sample: bool = True,
        frames_upbound: int = 0,
        frame_indices: list[int] = None,
    ):
        # video_file: scannet/scene00000_01
        meta_info = self.scene[video_id]
        frame_files = meta_info["images"]

        # TODO: Hard CODE: Determine the indices for uniformly sampling 10 frames
        if force_sample:
            num_frames_to_sample = frames_upbound

        # For scannet, the RGB camera data is temporally synchronized with the depth sensor via hardware, providing synchronized depth and color capture at 30Hz
        # We follow embodiedscan by sampling one out of every ten images.
        if frame_indices is not None:
            assert len(frame_indices) == frames_upbound
            # print(f"Using frame indices: {frame_indices}")
            sampled_indices = frame_indices
        else:
            total_frames = len(frame_files)
            sampled_indices = np.linspace(0, total_frames - 1, num_frames_to_sample, dtype=int)

        return [frame_files[i] for i in sampled_indices]

    def calculate_world_coords(
        self,
        video_id: str,
        frame_files,
        do_normalize=False,
    ):
        meta_info = self.scene[video_id]
        dataset_name = video_id.split("/")[0]
        scene_id = video_id.split("/")[-1]

        axis_align_matrix = torch.from_numpy(np.array(meta_info["axis_align_matrix"]))

        depths = []
        poses = []

        # Read and store the sampled frames
        for frame in frame_files:

            # depth image
            depth_path = os.path.join(self.frame_folder, frame["depth_path"])
            with Image.open(depth_path) as depth_img:
                depth = np.array(depth_img).astype(np.int32)
                depths.append(torch.from_numpy(depth))

            # pose
            poses.append(torch.from_numpy(frame["cam2global"]))

        depths = torch.stack(depths)  # (V, H, W)
        poses = torch.stack([axis_align_matrix @ pose for pose in poses])  # (V, 4, 4)

        if dataset_name == "scannet":
            if "depth_cam2img" in meta_info:
                depth_intrinsic = np.array(meta_info.get("depth_cam2img"))[:3, :3]  # Use 3x3 intrinsic matrix
            else:
                depth_intrinsic = np.array(frame.get("depth_cam2img"))[:3, :3]
        else:
            if "cam2img" in meta_info:
                depth_intrinsic = np.array(meta_info.get("cam2img"))[:3, :3]  # Use 3x3 intrinsic matrix
            else:
                depth_intrinsic = np.array(frame.get("cam2img"))[:3, :3]

        depth_intrinsic = torch.from_numpy(depth_intrinsic)
        depth_intrinsic = depth_intrinsic.unsqueeze(0).repeat(len(frame_files), 1, 1)

        depth_scale = 4000 if dataset_name == "matterport3d" else 1000
        world_coords = unproject(depth_intrinsic.float(), poses.float(), depths.float(), depth_scale)  # (V, H, W, 3)

        cam_coords = unproject_camera_coords(depth_intrinsic.float(), depths.float(), depth_scale)  # (V, H, W, 3)

        if do_normalize:
            world_coords = torch.maximum(world_coords, self.pc_min[scene_id].to(world_coords.device))
            world_coords = torch.minimum(world_coords, self.pc_max[scene_id].to(world_coords.device))

        if "cam2img" in meta_info:
            image_intrinsic = np.array(meta_info.get("cam2img"))[:3, :3]  # Use 3x3 intrinsic matrix
        else:
            image_intrinsic = np.array(frame.get("cam2img"))[:3, :3]

        return {
            "world_coords": world_coords,
            "cam_coords": cam_coords,
            "poses": poses.numpy(),
            "image_intrinsic": image_intrinsic,
        }

    def get_3d_features(self, video_id, model_id="pi3"):
        raise NotImplementedError("VGGT feature should be deprecated")
        path_dict = {
            "vggt": "<your-path>/VGGT-Feature/video3d-32f",
        }
        feature_path = os.path.join(path_dict[model_id], video_id, model_id+".pkl.zst")
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"Feature path {feature_path} does not exist")
        return feature_path

    def get_points(self, video_id, model_id="pi3"):
        path_dict = {
            "pi3": "<your-path>/Pi3-Points/video3d-32f-aligned-Sep6",
        }
        points_path = os.path.join(path_dict[model_id], video_id, model_id+".pkl.zst")
        if not os.path.exists(points_path):
            raise FileNotFoundError(f"Points path {points_path} does not exist")
        return points_path

    def get_depth_paths(self, frame_files, model_id="depth"):
        path_dict = {
            "depth": "<your-path>/Depths/video3d_16frames",
        }
        return [os.path.join(path_dict[model_id], f'{os.path.splitext(frame["img_path"])[0]}.png') for frame in frame_files]

    def preprocess(
        self,
        video_id: str,
        force_sample: bool = True,
        frames_upbound: int = 0,
        frame_indices: list[int] = None,
    ):

        dataset_name = video_id.split("/")[0]
        assert dataset_name in ["scannet", "matterport3d", "3rscan", "arkitscenes"]

        frame_files = self.sample_frame_files(
            video_id,
            force_sample=force_sample,
            frames_upbound=frames_upbound,
            frame_indices=frame_indices,
        )

        video_dict = self.calculate_world_coords(
            video_id,
            frame_files,
            do_normalize=("norm" in self.frame_sampling_strategy),
        )
        world_coords = video_dict["world_coords"]
        V, H, W, _ = world_coords.shape
        world_coords_list = [world_coords[v].numpy() for v in range(V)]
        cam_coords_list = [video_dict["cam_coords"][v].numpy() for v in range(V)]

        # vggt feature
        feature_3d_path = None
        if self.enable_feature_3d:
            feature_3d_path = self.get_3d_features(video_id, model_id="vggt")
            # feature_3d = self.get_3d_features(video_id, model_id='vggt')
            # feature_3d: (1, 32, 1036, 2048)

        # vggt points
        points_path = None
        if self.ablate_pi_points:
            points_path = self.get_points(video_id, model_id="pi3")

        # depth 3d feature
        depth_paths = None
        if self.enable_depth:
            depth_paths = self.get_depth_paths(frame_files, model_id="depth")

        """
        # rotate to our coordinate system
        theta = np.pi / 2  # 90 degrees in radians
        R_ydown = np.array([
            [1, 0, 0],
            [0, np.cos(theta), np.sin(theta)], # Note the sign change here
            [0, -np.sin(theta), np.cos(theta)] # and here
        ])

        global_rotation_4x4 = np.eye(4)
        global_rotation_4x4[0:3, 0:3] = R_ydown.T

        # [[0, 1, 0], [0, 0, -1], [1, 0, 0]]
        rotated_coords = []
        rotated_poses = []
        for coords, pose in zip(world_coords_list, video_dict["poses"]):
            new_coords = coords.copy()
            new_pose = pose.copy()
            rotated_coords.append(new_coords @ R_ydown)
            rotated_poses.append(global_rotation_4x4 @ new_pose)
        """

        # align to first view
        assert self.enable_points_align, "Points alignment is not enabled"
        if self.enable_points_align:
            ego_coords, ego_cameras = align_to_first_view(world_coords_list, video_dict["poses"])
        else:
            # print("Not aligning points to first view")
            ego_coords = world_coords_list
            ego_cameras = video_dict["poses"]

        if self.enable_incorrect_rotation:
            print("Using incorrect rotation, should not be used for training anymore, looking into this")
            # Rotate to our coordinate system, no need to flip anymore because we do align to first view first
            R_xup = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
            rotated_coords = []
            for coords in ego_coords:
                new_coords = coords.copy()
                rotated_coords.append(new_coords @ R_xup)
            flattened_rotated_coords = np.vstack([pm.reshape(-1, 3) for pm in rotated_coords])
        else:
            rotated_coords = ego_coords
            flattened_rotated_coords = np.vstack([pm.reshape(-1, 3) for pm in rotated_coords])

        # boundry
        rotated_coords_flat = flattened_rotated_coords.reshape(-1, 3)
        x_min, x_max = rotated_coords_flat[:, 0].min().item(), rotated_coords_flat[:, 0].max().item()
        y_min, y_max = rotated_coords_flat[:, 1].min().item(), rotated_coords_flat[:, 1].max().item()
        z_min, z_max = rotated_coords_flat[:, 2].min().item(), rotated_coords_flat[:, 2].max().item()
        boundry = torch.tensor([x_min, x_max, y_min, y_max, z_min, z_max])

        # Find min and max values across all points
        min_vals = rotated_coords_flat.min(axis=0)
        max_vals = rotated_coords_flat.max(axis=0)

        ego_coords_norm = []
        for coords in rotated_coords:
            new_coords = coords.copy()
            new_coords = 2 * (new_coords - min_vals) / (max_vals - min_vals) - 1
            ego_coords_norm.append(new_coords)

        rgb_frame_files = [os.path.join(self.frame_folder, frame["img_path"]) for frame in frame_files]

        return {
            "frame_files": rgb_frame_files,
            "world_coords": world_coords_list,
            "camera_coords": cam_coords_list,
            "video_size": len(frame_files),
            "boundry": boundry,
            "objects": self.scan2obj[video_id] if dataset_name == "scannet" else None,
            "world_coords_norm": ego_coords_norm,
            "poses": video_dict["poses"],
            "image_intrinsic": video_dict["image_intrinsic"],
            "feature_3d_path": feature_3d_path,
            "depth_paths": depth_paths,
            "points_path": points_path,
        }

    def process_3d_video(
        self,
        video_id: str,
        force_sample: bool = True,
        frames_upbound: int = 0,
        frame_indices: list[int] = None,
    ): 
        # print(f"Processing 3D video {video_id} with frame indices: {frame_indices}")
        video_dict = self.preprocess(
            video_id,
            force_sample,
            frames_upbound,
            frame_indices,
        )
        return video_dict

    def discrete_point(self, xyz):
        xyz = torch.tensor(xyz)
        if self.min_xyz_range is not None:
            xyz = torch.maximum(xyz, self.min_xyz_range.to(xyz.device))
        if self.max_xyz_range is not None:
            xyz = torch.minimum(xyz, self.max_xyz_range.to(xyz.device))
        if self.min_xyz_range is not None:
            xyz = xyz - self.min_xyz_range.to(xyz.device)

        xyz = xyz / self.voxel_size
        return xyz.round().int().tolist()


def merge_video_dict(video_dict_list):
    new_video_dict = {}
    new_video_dict["box_input"] = []
    for k in video_dict_list[0]:
        if k in ["world_coords", "images", "objects"]:
            new_video_dict[k] = torch.stack([video_dict[k] for video_dict in video_dict_list])
        elif k in ["box_input"]:
            for video_dict in video_dict_list:
                if video_dict[k] is not None:
                    new_video_dict["box_input"].append(video_dict[k])

    new_video_dict["box_input"] = torch.Tensor(new_video_dict["box_input"])
    return new_video_dict
