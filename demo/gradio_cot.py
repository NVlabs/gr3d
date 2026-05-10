import argparse
import copy
import io
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

# add main path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

import gradio as gr
from gradio_box_promptable_image import BoxPromptableImage
from utils.som import draw_mask_and_number_on_image
# from utils.vis_utils import generate_3d_box_html, load_js_scripts, parse_json
from utils.markdown import markdown_default, process_markdown

import llava
from llava import conversation as clib
from llava.utils import disable_torch_init
from llava.utils import distributed as dist

sys.path.append("/lustre/fs12/portfolios/nvr/users/yangf/project/SpatialAgent/ovmono3d")
# from cubercnn import util, vis
# from geocalib import GeoCalib

examples = [
    [{"image": "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/rwqa/rwqa_1.png", "points": [[]]}],
    [{"image": "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/rwqa/rwqa_2.png", "points": [[]]}],
    [{"image": "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/rwqa/rwqa_3.png", "points": [[]]}],
    [{"image": "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/rwqa/rwqa_4.png", "points": [[]]}],
    [{"image": "/home/anchiehc/project/SpatialAgents/RVILA/demo_images/rwqa/rwqa_5.png", "points": [[]]}],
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


def segment_using_boxes(input_str, prompt_dict):
    raw_image, prompts = prompt_dict["image"], prompt_dict["points"]
    print(prompt_dict["points"])
    if len(prompts) == 0:
        return [], raw_image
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
        for bbox in bboxes:
            zero_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            x1, y1, x2, y2 = map(int, bbox)
            zero_mask[y1:y2, x1:x2] = 1
            seg_masks.append(zero_mask)

        if len(seg_masks) > 0:
            region_labels = [f"Region {i}" for i in range(len(seg_masks))]
            image_rgb = cv2.resize(raw_image, (int(640 / (raw_image.shape[0]) * (raw_image.shape[1])), 640))
            segmented_image = draw_mask_and_number_on_image(
                image_rgb, seg_masks, region_labels, label_mode="1", alpha=0.5, anno_mode=["Mask"]
            )

    return seg_masks, segmented_image


def inference_vlm(input_str, prompt_dict, seg_masks):
    media = {}
    media_config = defaultdict(dict)

    pil_image = PIL.Image.fromarray(prompt_dict["image"])
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    prompt = [pil_image]
    prompt = prompt + [input_str]
    # prompt.append(input_str)
    # conversation = [{"from": "human", "value": prompt}]
    # media = extract_media(conversation, model.config, draft=True)

    # model.config.image_processor = model.vision_tower.image_processor
    # processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
    #     [pil_image], conversation[0]["value"], model.config
    # )
    # media["image"] = [_image.bfloat16() for _image in processed_images]
    # conversation[0]["value"] = processed_prompt

    image_hw = pil_image.size[::-1]
    # if len(seg_masks) > 0:
    #     processed_masks = dynamic_process_masks([Mask("mask", np.stack(seg_masks))], image_hw, model.config)
    #     media["mask"] = [_mask if _mask is not None else _mask for _mask in processed_masks]
    #     media["mask"] = [_mask.cuda() for _mask in processed_masks]
    # else:
    #     media["mask"] = [None for _image in media["image"]]

    # media["image"] = [_image.cuda() for _image in media["image"]]
    # media_config["image"]["block_lengths"] = block_lengths


    # print(conversation)
    # input_ids = tokenize_conversation(conversation, model.tokenizer, add_generation_prompt=True).unsqueeze(0)
    generation_config = model.default_generation_config
    generation_config.do_sample = False

    # output_ids = model.generate(
    #     input_ids=input_ids.cuda(),
    #     media=media,
    #     media_config=media_config,
    #     generation_config=generation_config,
    #     logits_processor=None,
    # )

    # short_answer, full_response = model.generate_content(prompt, generation_config=generation_config, streaming_cot=True, cot_return_full_output=True)
    full_response = model.generate_content(prompt, generation_config=generation_config, streaming_cot=False, cot_return_full_output=True)

    print(full_response)
    # response = json.loads(response)

    matches = re.findall(r"<box>\*\*Image-1\*\*\[(.*?)\]</box>", full_response)
    if len(matches) > 0:
        boxes = [list(map(float, m.split(","))) for m in matches]
        denormalized_box = [[box[0] * image_hw[1], box[1] * image_hw[0], box[2] * image_hw[1], box[3] * image_hw[0]] for box in boxes]
        
        seg_masks = []
        for bbox in denormalized_box:
            zero_mask = np.zeros((image_hw[0], image_hw[1]), dtype=np.uint8)
            x1, y1, x2, y2 = map(int, bbox)
            zero_mask[y1:y2, x1:x2] = 1
            seg_masks.append(zero_mask)

        region_labels = [f"Region {i}" for i in range(len(seg_masks))]
        image_rgb = cv2.resize(prompt_dict["image"], (int(640 / (prompt_dict["image"].shape[0]) * (prompt_dict["image"].shape[1])), 640))
        segmented_image = draw_mask_and_number_on_image(
            image_rgb, seg_masks, region_labels, label_mode="1", alpha=0.5, anno_mode=["Box", "Mark"]
        )
    else:
        segmented_image = prompt_dict["image"]


    return segmented_image, full_response

    """

    pattern = r'<3d_box\s+center="([^"]+)"\s+dimensions="([^"]+)"\s+rotation="([^"]+)"\s+alt="([^"]+)">(.*?)</3d_box>'
    match = re.search(pattern, response.strip())
    if not match:
        raise ValueError("Pattern not matched.")

    center_str, dim_str, rot_str, alt, label = match.groups()
    box_center = [float(x) for x in center_str.split(",")]
    box_dimension = [float(x) for x in dim_str.split(",")][2::-1]
    box_rot_euler = [float(x) for x in rot_str.split(",")]
    box_3d = box_center + box_dimension + box_rot_euler
    dets = [{"label": alt, "box_3d": box_3d}]

    image_geo = torch.tensor((prompt_dict["image"].transpose((2, 0, 1))) / 255.0, dtype=torch.float).cuda()
    geo_results = geocalib_model.calibrate(image_geo, camera_model="simple_radial")
    K = geo_results["camera"].K[0].cpu().numpy()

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
    """
    #     response = """[
    #   {"label": "pillow","box_3d": [0.73,0.8,1.58,0.51,0.22,0.47,-179,5,-176]},
    #   {"label": "pillow","box_3d": [0.36,0.79,2.47,0.51,0.22,0.47,-4,70,1]},
    #   {"label": "pillow","box_3d": [0.19,0.7,2.76,0.5,0.38,0.38,-150,87,-146]},
    #   {"label": "pillow","box_3d": [-1.05,0.61,5.21,0.48,0.33,0.19,-171,82,-167]}
    # ]"""
    # html = generate_3d_box_html(pil_image, response)
    
    return detection_image, topdown_image, response


def inference(*args):
    seg_masks, segmented_image = segment_using_boxes(*args)
    # colorized_depth = get_depth_map(*args)
    detection_image, generated_text = inference_vlm(*args, seg_masks)
    return detection_image, generated_text
    # detection_image, topdown_image, generated_text = inference_vlm(*args, seg_masks)
    # return segmented_image, detection_image, topdown_image, generated_text
    # inference_depth(*args)


def build_promptable_segmentation_tab(prompter, label, process):

    output_img_seg = gr.Image()

    with gr.Blocks() as tab_layout:
        with gr.Row(equal_height=False):
            with gr.Column():

                with gr.Column(variant="panel"):
                    input_image = prompter(label=label)

                    # with gr.Row():
                    #     use_segmentation = gr.Checkbox(label="Use SAM", value=True)

                    with gr.Row():
                        input_str = gr.Textbox(
                            lines=1,
                            placeholder="Type in the text instruction here.",
                            label="Text Instruction",
                            show_label=False,
                        )

                    with gr.Row():
                        clear_btn = gr.ClearButton(components=[input_image, input_str])
                        submit_btn = gr.Button("Submit", variant="primary")

                with gr.Column():
                    gr.Examples(examples=examples, inputs=[input_image])

            # with gr.Column():
            #     with gr.Row():
            #         output_img_seg = gr.Image()
            #     with gr.Row():
            #         output_img_det = gr.Image()
            #     with gr.Row():
            #         output_topdown = gr.Image()
            with gr.Column():
                with gr.Column(variant="panel"):
                    output_img_seg.render()
                    # output_txt = gr.Markdown(markdown_default)
                    output_txt = gr.Text()

        # submit_btn.click(
        #     lambda *args: process(*args),
        #     [input_str, input_image],
        #     [output_img_seg, output_img_det, output_topdown, output_txt],
        # )
        submit_btn.click(
            lambda *args: process(*args),
            [input_str, input_image],
            [output_img_seg, output_txt],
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
        default="../runs/train/vgr-sanity",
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
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()

    # if no depth model then init one
    model.depth_processor, model.depth_estimator = model.init_depth_model()
    model.depth_estimator.to(model.vision_tower.device)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # geocalib_model = GeoCalib().to(device)

    demo = build_demo()
    demo.launch(share=True, debug=True)