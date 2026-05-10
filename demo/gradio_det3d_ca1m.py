from typing import Any


import argparse
import copy
import io
import json
import os
import re
import sys
from pathlib import Path
from termcolor import colored
import random


import cv2
import numpy as np
import PIL
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# add main path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

import gradio as gr
from gradio_box_promptable_image import BoxPromptableImage
from utils.som import draw_mask_and_number_on_image
# from utils.vis_util import generate_3d_box_html, load_js_scripts, parse_json

import llava
from llava.media import Image, Mask
from llava.utils import disable_torch_init
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation

sys.path.append("/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/ovmono3d")
from cubercnn import util, vis
from geocalib import GeoCalib

"""
# random sample 20 images from CA-1M
ca1m_root_path = (
    "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/CA-1M-EXT/val"
)

scene_frame_list = []
scene_list = os.listdir(ca1m_root_path)

print("Building examples...")
for scene in tqdm(scene_list, total=len(scene_list)):
    # get all frame id in the scene folder
    valid_frame_ids = set()
    frame_list = os.listdir(os.path.join(ca1m_root_path, scene))
    for frame in frame_list:
        frame_id = frame.split(".")[0]
        valid_frame_ids.add(frame_id)
    # random sample 1 frame id from the valid frame ids
    # frame_id = random.sample(list[Any](valid_frame_ids), 10)[0]

    # check if the image path is valid
    # if not os.path.exists(item_dict["image"]):
    #     continue
    item_dict = {
        "scene": scene,
        "frame_id": frame_id,
        "image": os.path.join(ca1m_root_path, scene, f"{frame_id}.wide/image.png"),
    }
    scene_frame_list.append(item_dict)


# random sample 20 scene frame list with seed 42
random.seed(42)
scene_frame_list = random.sample(scene_frame_list, 100)

examples = []
for item in scene_frame_list:
    K_path = os.path.join(ca1m_root_path, item["scene"], f"{item['frame_id']}.wide/image/K.json")
    with open(K_path, "r") as f:
        K = json.load(f)
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]

    # add to examples
    examples.append([{"image": item["image"], "points": [[]]}, fx, fy, cx, cy])
"""

examples = [
    [
        {
            "image": "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/omni3d/datasets/hypersim/ai_014_006/images/scene_cam_00_final_preview/frame.0051.tonemap.jpg",
            "points": [[]],
        },
        885.94,
        885.65,
        511.5,
        383.5,
    ],
]


def vis_detection(pil_image, dets, K):
    # Convert PIL image to numpy array
    im = np.array(pil_image)

    K = np.array(K)
    meshes = []
    meshes_text = []

    if len(dets) > 0:
        for idx, det in enumerate(dets):

            bbox3D = det["box_3d"][:6]

            color = [c / 255.0 for c in util.get_color(idx)]

            euler_angles = det["box_3d"][-3:]
            r_back = R.from_euler("xyz", euler_angles, degrees=True)
            rot_matrix_back = r_back.as_matrix()

            box_mesh = util.mesh_cuboid(bbox3D, rot_matrix_back.tolist(), color=color)
            meshes.append(box_mesh)
            meshes_text.append(f'{det["label"]}')

    if len(meshes) > 0:
        im_drawn_rgb, im_topdown, _ = vis.draw_scene_view(
            im, K, meshes, text=meshes_text, scale=im.shape[0], blend_weight=0.5, blend_weight_overlay=0.85
        )
        # Resize im_topdown to match im_drawn_rgb width
        # if im_drawn_rgb.shape[1] != im_topdown.shape[1]:
        #     target_width = im_drawn_rgb.shape[1]
        #     target_height = int(im_topdown.shape[0] * (target_width / im_topdown.shape[1]))
        #     im_topdown = cv2.resize(im_topdown, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
        # im_concat = np.concatenate((im_drawn_rgb, im_topdown), axis=0)
        return PIL.Image.fromarray(im_drawn_rgb.astype(np.uint8)), PIL.Image.fromarray(im_topdown.astype(np.uint8))
    else:
        raise ValueError("No detections found")
        # im_concat = im

    # Convert back to PIL and return
    # return PIL.Image.fromarray(im_concat.astype(np.uint8))


def get_box_inputs(prompts):
    box_inputs = []
    for prompt in prompts:
        if prompt[2] == 2.0 and prompt[5] == 3.0:
            box_inputs.append((prompt[0], prompt[1], prompt[3], prompt[4]))

    return np.array(box_inputs)


def segment_using_boxes(input_str, prompt_dict, cot_mode, fx, fy, cx, cy):
    raw_image, prompts = prompt_dict["image"], prompt_dict["points"]
    print(prompt_dict["points"])
    if len(prompts) == 0:
        return [], raw_image, []
    else:
        orig_h, orig_w = raw_image.shape[:2]
        bboxes = np.array(get_box_inputs(prompts))

        seg_masks = []
        segmented_image = raw_image

        # if use_segmentation:
        #     pass
        #     # sam_predictor.set_image(raw_image)
        #     # for bbox in bboxes:
        #     #     masks, scores, logits = sam_predictor.predict(box=np.asarray(bbox), multimask_output=True)
        #     #     seg_masks.append(masks[np.argmax(scores)].astype(np.uint8))

        # else:
        # using bounding box
        normalized_bbox = []
        for bbox in bboxes:
            zero_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            x1, y1, x2, y2 = map(int, bbox)
            zero_mask[y1:y2, x1:x2] = 1
            seg_masks.append(zero_mask)
            normalized_bbox.append([x1/orig_w, y1/orig_h, x2/orig_w, y2/orig_h])

        if len(seg_masks) > 0:
            region_labels = [f"Region {i}" for i in range(len(seg_masks))]
            image_rgb = cv2.resize(raw_image, (int(640 / (raw_image.shape[0]) * (raw_image.shape[1])), 640))
            segmented_image = draw_mask_and_number_on_image(
                image_rgb, seg_masks, region_labels, label_mode="1", alpha=0.5, anno_mode=["Mask"]
            )

    return seg_masks, segmented_image, normalized_bbox

import supervision as sv

def visualize_cot(full_cot, pil_image):
    matches = re.findall(r"<box>\*\*Image-1\*\*\[(.*?)\]</box>", full_cot)

    if len(matches) > 0:
        try:
            boxes = [list(map(float, m.split(","))) for m in matches]
            denormalized_box = [
                [
                    box[0] * pil_image.width,  # x1 = norm_x1 * width
                    box[1] * pil_image.height,  # y1 = norm_y1 * height
                    box[2] * pil_image.width,  # x2 = norm_x2 * width
                    box[3] * pil_image.height,  # y2 = norm_y2 * height
                ]
                for box in boxes
            ]
        except Exception as e:
            denormalized_box = []

        if len(denormalized_box) > 0:
            # ------------------------------------------------------------------
            # Use supervision to annotate bounding boxes
            # ------------------------------------------------------------------
            xyxy = np.array(denormalized_box, dtype=np.float32)
            class_ids = np.array(list(range(len(xyxy))))
            class_names = ["the bottle that could be leaking fluid"]

            # we don't need class_id/confidence here, just boxes
            detections = sv.Detections(
                xyxy=xyxy,
                class_id=class_ids,
            )

            corner_annotator = sv.BoxAnnotator(thickness=6)
            # annotate expects an image-like object; we convert to ndarray
            annotated_frame = corner_annotator.annotate(
                scene=np.array(pil_image),
                detections=detections,
            )
            label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=class_names)

            # convert back to PIL for the rest of the pipeline
            rt_image = PIL.Image.fromarray(annotated_frame)
    else:
        rt_image = pil_image
    return rt_image


def inference_vlm(input_str, prompt_dict, cot_mode, fx, fy, cx, cy, seg_masks, normalized_bbox):
    media = {}
    media_config = defaultdict(dict)

    pil_image = PIL.Image.fromarray(prompt_dict["image"])
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    print(colored(f"Input image H: {pil_image.height}, W: {pil_image.width}", "red", attrs=["bold"]))

    image_geo = torch.tensor((prompt_dict["image"].transpose((2, 0, 1))) / 255.0, dtype=torch.float).cuda()
    geo_results = geocalib_model.calibrate(image_geo, camera_model="pinhole")
    K = geo_results["camera"].K[0].cpu().numpy()
    print(colored(f"Estimated fx: {K[0][0]}, fy: {K[1][1]}, cx: {K[0][2]}, cy: {K[1][2]}", "yellow", attrs=["bold"]))

    if fx == 0 and fy == 0 and cx == 0 and cy == 0:
        K = K
    else:
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    # K = np.array([[721.5377, 0.0, 609.5593], [0.0, 721.5377, 172.854], [0.0, 0.0, 1.0]])
    """
    focal_length_ndc = 4.0
    focal_length = focal_length_ndc * pil_image.height / 2
    px, py = pil_image.width / 2, pil_image.height / 2
    K = np.array([
        [focal_length, 0.0, px], 
        [0.0, focal_length, py], 
        [0.0, 0.0, 1.0]
    ])
    print(f"K from focal_length: {K}")
    """

    """
    K = np.array([[529.5, 0, 365.0], [0, 529.5, 265.0], [0, 0, 1]])
    print(f"K from hardcoded: {K}")
    """

    prompt = []
    prompt.append(input_str)
    if len(normalized_bbox) > 0:
        mask = Mask("bbox", normalized_bbox)
        content = [Image(pil_image, K=K.tolist()), input_str, mask]
    else:
        content = [Image(pil_image, K=K.tolist()), input_str]

    generation_config = model.default_generation_config
    generation_config.do_sample = False

    if cot_mode:
        _, response = model.generate_content(
            content,
            generation_config=generation_config,
            streaming_cot=True,
            append_cot_prefix=True,
            cot_return_full_output=True,
        )
    else:
        response = model.generate_content(
            content, generation_config=generation_config
        )

    print(colored(f"Response: {response}", "green", attrs=["bold"]))

    pattern = r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
    match = re.search(pattern, response.strip())
    if not match:
        detection_image = topdown_image = pil_image
    else:

        center_str, dim_str, rot_str, alt, label = match.groups()
        box_center = [float(x) for x in center_str.split(",")]
        box_dimension = [float(x) for x in dim_str.split(",")][2::-1]
        box_rot_euler = [float(x) for x in rot_str.split(",")]
        box_3d = box_center + box_dimension + box_rot_euler
        dets = [{"label": alt, "box_3d": box_3d}]

        # focal_length_ndc = 4.0
        # focal_length = focal_length_ndc * image_hw[0] / 2
        # px, py = image_hw[1]/2, image_hw[0]/2

        # K = np.array([
        #     [focal_length, 0.0, px],
        #     [0.0, focal_length, py],
        #     [0.0, 0.0, 1.0]
        # ])

        # convert response to 3d boxes
        detection_image, topdown_image = vis_detection(pil_image, dets, K.tolist())
        
        try:
            topdown_image = visualize_cot(response, pil_image)
        except Exception as e:
            print(colored(f"Error in visualize_cot: {e}", "red", attrs=["bold"]))
            topdown_image = pil_image
        #     response = """[
        #   {"label": "pillow","box_3d": [0.73,0.8,1.58,0.51,0.22,0.47,-179,5,-176]},
        #   {"label": "pillow","box_3d": [0.36,0.79,2.47,0.51,0.22,0.47,-4,70,1]},
        #   {"label": "pillow","box_3d": [0.19,0.7,2.76,0.5,0.38,0.38,-150,87,-146]},
        #   {"label": "pillow","box_3d": [-1.05,0.61,5.21,0.48,0.33,0.19,-171,82,-167]}
        # ]"""
        # html = generate_3d_box_html(pil_image, response)

    return detection_image, topdown_image, response


def inference(*args):
    seg_masks, segmented_image, normalized_bbox = segment_using_boxes(*args)
    # colorized_depth = get_depth_map(*args)
    detection_image, topdown_image, generated_text = inference_vlm(*args, seg_masks, normalized_bbox)
    return segmented_image, detection_image, topdown_image, generated_text
    # inference_depth(*args)


def build_promptable_segmentation_tab(prompter, label, process):

    with gr.Blocks() as tab_layout:
        with gr.Row(equal_height=False):
            with gr.Column():

                with gr.Column(variant="panel"):
                    input_image = prompter(label=label)

                    # with gr.Row():
                    #     use_segmentation = gr.Checkbox(label="Use SAM", value=True)
                    with gr.Row():
                        cot_mode = gr.Checkbox(label="Use COT", value=False)
                    with gr.Row():
                        fx = gr.Number(value=0, label="fx")
                        fy = gr.Number(value=0, label="fy")
                        cx = gr.Number(value=0, label="cx")
                        cy = gr.Number(value=0, label="cy")

                    with gr.Row():
                        input_str = gr.Textbox(
                            lines=1,
                            placeholder="Type in the text instruction here.",
                            label="Text Instruction",
                            show_label=False,
                        )

                    with gr.Row():
                        clear_btn = gr.ClearButton(components=[input_image, input_str, cot_mode])
                        submit_btn = gr.Button("Submit", variant="primary")

                with gr.Column():
                    gr.Examples(examples=examples, inputs=[input_image, fx, fy, cx, cy])

            with gr.Column():
                with gr.Row():
                    output_img_seg = gr.Image()
                with gr.Row():
                    output_img_det = gr.Image()
                with gr.Row():
                    output_topdown = gr.Image()
                with gr.Row():
                    output_txt = gr.Text()

        submit_btn.click(
            lambda *args: process(*args),
            [input_str, input_image, cot_mode, fx, fy, cx, cy],
            [output_img_seg, output_img_det, output_topdown, output_txt],
        )

    return tab_layout


def build_demo():
    box_label = "Click to add region(s)"
    box_segmentation = build_promptable_segmentation_tab(BoxPromptableImage, box_label, inference)

    with gr.Blocks(theme="bethecloud/storj_theme") as demo:
        title_formatting = "<h1>RVILA</h1>"
        description = """
            This demo of RVILA allows you to prompt using boxes masks.

            ### Instructions ###

            * To reference a specific region, use `<mask>`.
            * Output in json. Detect the 3D bounding boxes of <mask>. Return a list where each entry contains the object name in "label" and its 3D bounding box in "box_3d".

            """

        gr.Markdown(title_formatting)
        gr.Markdown(description)

        gr.TabbedInterface(
            interface_list=[box_segmentation],
            tab_names=[
                "Main Demo",
            ],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=str, default="pytorch", choices=["pytorch"])
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--model-path",
        type=str,
        required=False,
        default="/home/yangf/project/SpatialAgent/RVILA/runs/train/rvila-nvila-lite-2b-omni3d-v0",
    )
    parser.add_argument("--model-base", type=str, default=None)
    args = parser.parse_args()

    # Model

    disable_torch_init()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = torch.bfloat16

    device = "cuda" if torch.cuda.is_available() else "cpu"
    geocalib_model = GeoCalib().to(device)

    depth_processor, depth_estimator = model.init_depth_model()
    depth_estimator.to(model.vision_tower.device)


    demo = build_demo()
    demo.launch(share=True, debug=True)
