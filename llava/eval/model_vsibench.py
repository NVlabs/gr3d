import argparse
import base64
import io
import itertools
import json
import os
import random
import re
from collections import defaultdict
from datasets import load_dataset
import cv2

import torch
import PIL
from termcolor import colored
from tqdm import tqdm
import numpy as np

import llava
from llava import conversation as clib
from llava.data.builder import DATASETS
from llava.utils import distributed as dist
from llava.utils.video_utils import VideoProcessor
from llava.media import Points, Image

from decord import VideoReader, cpu

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]

METRICS_FOR_MCA = {
    "accuracy": "exact_match",
}

METRICS_FOR_NA = {
    "MRA:.5:.95:.05": "partial(mean_relative_accuracy, start=.5, end=.95, interval=.05)",
}

NUM_WORDS = {
    "0": "zero",
    "none": "zero",   # mapping "none" → zero
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
    "23": "twenty-three",
    "24": "twenty-four",
    "25": "twenty-five",
    "26": "twenty-six",
    "27": "twenty-seven",
    "28": "twenty-eight",
    "29": "twenty-nine",
    "30": "thirty",
    "31": "thirty-one",
    "32": "thirty-two",
    "33": "thirty-three",
    "34": "thirty-four",
    "35": "thirty-five",
    "36": "thirty-six",
    "37": "thirty-seven",
    "38": "thirty-eight",
    "39": "thirty-nine",
    "40": "forty",
    "41": "forty-one",
    "42": "forty-two",
    "43": "forty-three",
    "44": "forty-four",
    "45": "forty-five",
    "46": "forty-six",
    "47": "forty-seven",
    "48": "forty-eight",
    "49": "forty-nine",
    "50": "fifty",
}

VSI_DATA_PATH = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/benchmarks/VSIBench"
VSI_POINTS_PATH = "/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/Pi3-Points/video3d-32f-aligned-Sep6"

# Build reverse mapping
WORD_NUMS = {v: k for k, v in NUM_WORDS.items()}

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

def replace_numbers(text: str, to_words=True) -> str:
    """
    Replace digits ↔ words in the given text.
    :param text: Input string
    :param to_words: True for digits→words, False for words→digits
    """
    mapping = NUM_WORDS if to_words else WORD_NUMS
    for k, v in mapping.items():
        pattern = r"\b" + re.escape(k) + r"\b"
        text = re.sub(pattern, v, text, flags=re.IGNORECASE)
    return text

def to_float(pred):
    try:
        pred = float(pred)
    except BaseException as e:
        pred = None
    return pred

def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()

def abs_dist_norm(pred, target):
    return abs(pred - target) / target

def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()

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


class ScannetppProcessor:
    def __init__(
        self,
        video_folder="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/playground/scannetpp/raw/",
        num_frames=32,
        enable_points_align=True,
    ):
        self.video_folder = video_folder
        self.num_frames = num_frames
        self.enable_points_align = enable_points_align

    def process(self, scene_name):
        scene_folder = os.path.join(self.video_folder, scene_name)
        annotation_path = os.path.join(scene_folder, "iphone", "pose_intrinsic_imu.json")

        with open(annotation_path, "r") as f:
            annotation = json.load(f)

        sorted_annotation = dict(sorted(annotation.items()))
        frame_ids = list(sorted_annotation.keys())

        total_frames = len(frame_ids)
        sampled_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        sampled_frames = [frame_ids[i] for i in sampled_indices]

        depths = []
        poses = []
        rgb_frame_files = []

        for frame_id in sampled_frames:
            meta_info = sorted_annotation[frame_id]

            rgbs_path = os.path.join(scene_folder, "iphone", "rgb", f"{frame_id}.jpg")
            pil_image = PIL.Image.open(rgbs_path)
            rgb_h, rgb_w = pil_image.size
            rgb_frame_files.append(os.path.join(scene_folder, "iphone", "rgb", f"{frame_id}.jpg"))

            depth_path = os.path.join(scene_folder, "iphone", "depth", f"{frame_id}.png")
            depth_image = PIL.Image.open(depth_path)
            depth = np.array(depth_image).astype(np.int32)
            depth = cv2.resize(depth, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST) 

            depths.append(torch.from_numpy(depth))
            poses.append(torch.from_numpy(np.array(meta_info["aligned_pose"])))

        depths = torch.stack(depths)  # (V, H, W)
        poses_torch = torch.stack([pose for pose in poses])

        depth_intrinsic = torch.from_numpy(np.array(meta_info["intrinsic"]))
        depth_intrinsic = depth_intrinsic.unsqueeze(0).repeat(len(sampled_frames), 1, 1)

        depth_scale = 1000
        world_coords = unproject(depth_intrinsic.float(), poses_torch.float(), depths.float(), depth_scale)  # (V, H, W, 3)

        V, H, W, _ = world_coords.shape
        world_coords_list = [world_coords[v].numpy() for v in range(V)]

        # rotate to our coordinate system
        theta = np.pi / 2  # 90 degrees in radians
        R_ydown = np.array([
            [1, 0, 0],
            [0, np.cos(theta), np.sin(theta)], # Note the sign change here
            [0, -np.sin(theta), np.cos(theta)] # and here
        ])

        global_rotation_4x4 = np.eye(4)
        global_rotation_4x4[0:3, 0:3] = R_ydown.T

        rotated_coords = []
        rotated_poses = []
        for coords, pose in zip(world_coords_list, poses):
            new_coords = coords.copy()
            new_pose = pose.numpy().copy()
            rotated_coords.append(new_coords @ R_ydown)
            rotated_poses.append(global_rotation_4x4 @ new_pose)

        # align to first view
        if self.enable_points_align:
            ego_coords, ego_cameras = align_to_first_view(rotated_coords, rotated_poses)
        else:
            print("Not aligning points")
            ego_coords = rotated_coords
            ego_cameras = rotated_poses
        
        # boundry
        flattened_ego_coords = np.vstack([pm.reshape(-1, 3) for pm in ego_coords])
        ego_coords_flat = flattened_ego_coords.reshape(-1, 3)

        # Find min and max values across all points
        min_vals = ego_coords_flat.min(axis=0)
        max_vals = ego_coords_flat.max(axis=0)

        ego_coords_norm = []
        for coords in ego_coords:
            new_coords = coords.copy()
            new_coords = 2 * (new_coords - min_vals) / (max_vals - min_vals) - 1
            ego_coords_norm.append(new_coords)

        return {
            "frame_files": rgb_frame_files,
            "world_coords": world_coords_list,
            "video_size": len(rgb_frame_files),
            "world_coords_norm": ego_coords_norm,
        }


def format_question_with_choices(question, options, correct_answer):
    # Label each option with (A), (B), ...
    labeled_options = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]  # 65 = 'A'

    # Append labeled options to the question
    formatted_question = f"{question} " + "Select from the following choices.\n" + "\n".join(labeled_options)
    # formatted_question += "\nPlease answer with: " + ", ".join([f"({chr(65 + i)})" for i in range(len(options))]) + "."

    # Transform correct_answer from number to letter (mapping: 0 -> A, 1 -> B, ...)
    correct_label = chr(65 + int(correct_answer))
    return formatted_question, correct_label


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = "torch.bfloat16"

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Read data list
    data_list = load_dataset("nyu-visionx/VSI-Bench")["test"].to_list()
    # shuffle data list with fix seed
    random.seed(42)
    random.shuffle(data_list)
    data_list = data_list[global_rank::world_size]

    # Init ScannetppProcessor and VideoProcessor
    scannetpp_processor = ScannetppProcessor()
    video_processor = VideoProcessor(
        video_folder="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/SVILA-3D-Data/",
        frame_sampling_strategy="uniform",
        enable_points_align=True,
    )

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []

        # prepare image
        if instance["dataset"] in ["arkitscenes", "scannet"]:
            if instance["dataset"] == "arkitscenes":
                video_id = f'{instance["dataset"]}/Validation/{instance["scene_name"]}'
            elif instance["dataset"] == "scannet":
                video_id = f'{instance["dataset"]}/{instance["scene_name"]}'

            video_dict = video_processor.process_3d_video(
                video_id,
                force_sample=True,
                frames_upbound=32,
            )
        elif instance["dataset"] == "scannetpp":
            video_dict = scannetpp_processor.process(instance["scene_name"])
        else:
            raise ValueError(f"Unsupported dataset: {instance['dataset']}")

        # Load frames
        # video_path = os.path.join(VSI_DATA_PATH, instance["dataset"], f"{instance['scene_name']}.mp4")
        # vr = VideoReader(video_path, ctx=cpu(0))
        # total_frame_num = len(vr)
        # uniform_sampled_frames = np.linspace(0, total_frame_num - 1, 32, dtype=int)

        # Ensure the last frame is included
        # if total_frame_num - 1 not in uniform_sampled_frames:
        #     uniform_sampled_frames = np.append(uniform_sampled_frames, total_frame_num - 1)

        # frame_idx = uniform_sampled_frames.tolist()
        # frame_files = vr.get_batch(frame_idx).asnumpy()
        # pil_frames = [PIL.Image.fromarray(file).convert("RGB") for file in frame_files]

        # points_path = os.path.join(VSI_POINTS_PATH, instance["scene_name"], "pi3.pkl.zst")
        # contents.append(Points(points_path))
        # print(f"Using pi3 points for vsibench!")

        contents.append(Points(video_dict["world_coords_norm"]))
        for frame_file in video_dict["frame_files"]:
            contents.append(Image(frame_file))

        if instance["question_type"] in ["object_counting", "room_size_estimation", "object_size_estimation", "object_abs_distance"]:
            question = instance["question"] + " Answer with only a number without any other text."
            answer = instance["ground_truth"]
        elif instance["question_type"] == "object_rel_direction_hard":
            question = instance["question"].split("?")[0] + "?"
            answer = instance["ground_truth"]
        else:
            question = instance["question"]
            answer = instance["ground_truth"]

        if instance["options"] is not None:
            options = [f"({opt[0]}){opt[2:]}" for opt in instance["options"]]
            question = f'{question} Select from the following choices.\n' + "\n".join(options)
            answer = f"({instance['ground_truth']})"

        contents.append(question)        
        response = model.generate_content(contents, generation_config=generation_config, use_points=False, init_vggt_model=False, init_pi3_model=False, use_depth=False)

        instance["response"] = response
        answer_all.append(
            {   
                "dataset": instance["dataset"],
                "question_type": instance["question_type"],
                "question": question,
                "answer": answer,
                "response": response,
            }
        )

        print(colored(question, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(answer, "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                if instance["question_type"] in MCA_QUESTION_TYPES:
                    # Extract first choice letter (A/B/C/D) using regex
                    answer_match = re.search(r"\b([A-D])\b", instance["answer"].upper())
                    response_match = re.search(r"\b([A-D])\b", instance["response"].upper())

                    # Default to incorrect if cannot parse either
                    correct = False
                    if answer_match and response_match:
                        correct = answer_match.group(1) == response_match.group(1)

                    instance["correct"] = correct
                    correct_all.append(correct)
                elif instance["question_type"] in NA_QUESTION_TYPES:
                    if instance["question_type"] == "object_counting" and not instance["response"].isdigit():
                        instance["response"] = replace_numbers(instance["response"], to_words=False)

                    try:
                        score = mean_relative_accuracy(to_float(fuzzy_matching(instance["response"])), to_float(instance["answer"]), 0.5, 0.95, 0.05)
                        instance["correct"] = score
                        correct_all.append(instance["correct"])

                    except BaseException as e:
                        print(e)
                        instance["correct"] = 0
                        correct_all.append(instance["correct"])

            # Step 1: Gather correct counts and totals by question_type
            counts_by_question_type = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                question_type = instance["question_type"]
                counts_by_question_type[question_type]["correct"] += instance["correct"]
                counts_by_question_type[question_type]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_question_type = {k: v["correct"] / v["total"] for k, v in counts_by_question_type.items()}
            accuracy_by_question_type["object_rel_direction"] = (
                sum(
                    [
                        accuracy_by_question_type.pop("object_rel_direction_easy"),
                        accuracy_by_question_type.pop("object_rel_direction_medium"),
                        accuracy_by_question_type.pop("object_rel_direction_hard"),
                    ]
                )
                / 3.0
            )
            accuracy_by_question_type["overall"] = sum([_ for _ in accuracy_by_question_type.values()]) / len(accuracy_by_question_type)

            # Step 3: Pretty print
            print("Accuracy by question type:")
            for question_type in accuracy_by_question_type:
                print(f"{question_type}: {accuracy_by_question_type[question_type] * 100:.2f}%")

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/vsibench_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved vsibench_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/metrics.json", "w") as f:
                json.dump(accuracy_by_question_type, f, indent=2)
            print(f"Saved metrics.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--answers-file", type=str, default="")
    parser.add_argument("--frame-sampling-strategy", type=str, default="uniform")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()

    eval_model(args)
