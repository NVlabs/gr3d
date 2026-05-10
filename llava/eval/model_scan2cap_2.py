import argparse
import json
import math
import os
from termcolor import colored
import itertools
import numpy as np

import torch
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Image
from llava.utils import distributed as dist
from llava.utils.video_utils import VideoProcessor


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()

def _scan2cap_question_modifier(text: str) -> str:
    text = text.replace("<coord>", "<mask>")
    return text.strip()


def eval_model(args):
    # Model
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Prepare data list
    data_list = json.load(open(os.path.expanduser(args.question_file)))
    data_list = data_list[global_rank::world_size]
    video_processor = VideoProcessor(
        video_folder=args.video_folder,
        frame_sampling_strategy=args.frame_sampling_strategy,
    )

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):

        question = _remove_media_tokens(instance["conversations"][0]["value"])
        question = _scan2cap_question_modifier(question)
        # SCANQA_PREFIX = "You have been given a video of a scene with multiple view points. Please answer the question from ScanQA:\n"
        # SCANQA_POSTFIX = "\nAnswer the question briefly and concisely following the ScanQA format."

        # question = question.replace("<image> ", "")
        # question = question.replace(" Answer the question simply.", "")
        # question = SCANQA_PREFIX + question + SCANQA_POSTFIX

        video_dict = video_processor.process_3d_video(
            instance["video"],
            force_sample=True,
            frames_upbound=32,
        )

        sam_file_path = f"/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/SVILA-3D-Data/svila_processed/scan2cap_masks/{instance['id']}.npy"
        assert os.path.exists(sam_file_path)
        sam_masks = np.load(sam_file_path).astype(np.uint8)


        contents = []
        for image_path in video_dict["frame_files"]:
            contents.append(Image(image_path))

        contents.append(question)

        response = model.generate_content(contents, generation_config=generation_config)

        print(colored(question, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["conversations"][1]["value"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        answer_all.append(
            {
                "dataset": instance["metadata"]["dataset"],
                "sample_id": instance["id"],
                "pred_response": response,
                "gt_response": instance["conversations"][1]["value"],
                "model_id": args.model_path,
                "question_type": instance["metadata"]["question_type"],
                "scene": instance["video"],
            }
        )

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/scanqa_output.json", "w") as f:
                json.dump(answer_all, f)
            print(f"Saved scanqa_output.json to {output_dir}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--frame-sampling-strategy", type=str, default="uniform")
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    args = parser.parse_args()

    eval_model(args)