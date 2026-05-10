import argparse
import base64
import io
import itertools
import json
import os
import random
import re
from collections import defaultdict

import torch
from PIL import Image
from termcolor import colored
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.data.builder import DATASETS
from llava.utils import distributed as dist

import os, re, textwrap
from PIL import Image, ImageDraw, ImageFont

# Try a nicer font; fall back to default if not found.
def get_font(size=18):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except:
            pass
    return ImageFont.load_default()

label_font = get_font(18)
caption_font = get_font(20)

# Different colors for fields
color_map = {
    "question": "blue",
    "answer": "green",
    "full_cot": "black",
}

def wrap_text(draw, text, font, max_width):
    # Wrap using textwrap first, then refine greedy line-breaks by pixel width.
    # This keeps things stable across different fonts.
    wrapped = []
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            wrapped.append("")  # blank line
            continue
        # rough wrap by chars to avoid very long words
        for line in textwrap.wrap(paragraph, width=80):
            # refine by pixel width
            words = line.split()
            cur = []
            for w in words:
                test = (" ".join(cur+[w])).strip()
                if draw.textlength(test, font=font) <= max_width or not cur:
                    cur.append(w)
                else:
                    wrapped.append(" ".join(cur))
                    cur = [w]
            if cur:
                wrapped.append(" ".join(cur))
    return wrapped

def visualize_cot(id, question, answer, full_cot, pil_image, output_dir):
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
            draw = ImageDraw.Draw(pil_image)

            # Draw boxes and labels
            for idx, box in enumerate(denormalized_box):
                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

                # Prepare label text "region {idx}"
                label = f"region {idx}"
                # Draw text with a stroke for readability
                tx, ty = x1 + 4, y1 + 4
                draw.text(
                    (tx, ty),
                    label,
                    font=label_font,
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )

            # Build caption from full paragraph
            caption_text = full_cot
            if not caption_text:
                caption_text = "(no caption)"

            # Collect texts: question, answer, explanation
            texts = {
                "question": question,
                "answer": answer,
                "full_cot": full_cot.strip().replace("\n", " "),
            }

            # Wrap lines for each field
            padding = 16
            max_text_width = pil_image.width - 2 * padding
            tmp_draw = ImageDraw.Draw(pil_image)
            wrapped_fields = {}
            for key, text in texts.items():
                if not text:
                    continue
                wrapped_fields[key] = wrap_text(tmp_draw, f"{key.upper()}: {text}", caption_font, max_text_width)

            # Compute caption height
            line_height = caption_font.getbbox("Ay")[3] - caption_font.getbbox("Ay")[1]
            caption_height = sum(len(lines) for lines in wrapped_fields.values()) * line_height + (len(wrapped_fields)+1) * padding

            # Make new canvas
            new_img = Image.new("RGB", (pil_image.width, pil_image.height + caption_height), "white")
            new_img.paste(pil_image, (0, 0))

            # Draw captions
            cap_draw = ImageDraw.Draw(new_img)
            y = pil_image.height + padding
            for key, lines in wrapped_fields.items():
                for line in lines:
                    cap_draw.text((padding, y), line,
                                font=caption_font,
                                fill=color_map.get(key, "black"))
                    y += line_height
                y += padding // 2  # small gap between sections

            # Save
            out_path = f"{output_dir}/visualize/id={id}.png"
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            new_img.save(out_path)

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

    # Load SVILA model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=eval(args.dtype))
    model.config.model_dtype = eval(args.dtype)

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Read data list
    data_list = []
    data_list = json.load(open(args.question_file))
    data_list = data_list[global_rank::world_size]

    id = 0
    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []

        # prepare image
        image_data = base64.b64decode(instance["image"])
        pil_image = Image.open(io.BytesIO(image_data))
        contents.append(pil_image)

        # format into multi-choice question
        q_formatted, correct_letter = format_question_with_choices(
            instance["question"], instance["answer_options"], instance["answer"]
        )
        contents.append(q_formatted)

        streaming_cot = False

        # response, full_cot = model.generate_content(
        #     contents, generation_config=generation_config, streaming_cot=False, cot_return_full_output=True
        # )

        response = model.generate_content(
            contents,
            generation_config=generation_config,
            streaming_cot=streaming_cot,
            append_cot_prefix=streaming_cot,
            cot_return_full_output=False,
        )

        instance["response"] = response
        # instance["full_cot"] = full_cot

        answer_all.append(
            {
                "relation": instance["relation"],
                "question": q_formatted,
                "answer": correct_letter,
                "answer_text": instance["answer_options"][instance["answer"]],
                "response": response,
            }
        )

        # if (
        #     len(instance["response"].lower()) > 1
        #     and instance["response"].lower() in instance["answer_options"][instance["answer"]].lower()
        # ):
        #     breakpoint()

        print(colored(q_formatted, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(correct_letter, "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        # if full_cot:
        #     # visualize_cot(id, q_formatted, correct_letter, full_cot, pil_image, args.output_dir)
        #     id += 1

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            for instance in answer_all:
                # Extract first choice letter (A/B/C/D) using regex
                answer_match = re.search(r"\b([A-D])\b", instance["answer"].upper())
                response_match = re.search(r"\b([A-D])\b", instance["response"].upper())

                # Default to incorrect if cannot parse either
                correct = False
                if answer_match and response_match:
                    correct = answer_match.group(1) == response_match.group(1)

                if instance["answer_text"] == instance["response"]:
                    correct = True

                if len(instance["response"].lower()) > 1 and instance["response"].lower() in instance["answer_text"].lower():
                    correct = True

                instance["correct"] = correct
                correct_all.append(correct)

            # Step 1: Gather correct counts and totals by question_type
            counts_by_relation = defaultdict(lambda: {"correct": 0, "total": 0})
            for instance in answer_all:
                relation = instance["relation"]
                counts_by_relation[relation]["correct"] += int(instance["correct"])
                counts_by_relation[relation]["total"] += 1

            # Step 2: Compute accuracy
            accuracy_by_relation = {k: v["correct"] / v["total"] for k, v in counts_by_relation.items()}

            # Step 3: Pretty print
            print("Accuracy by relation:")
            for relation in accuracy_by_relation:
                print(f"{relation}: {accuracy_by_relation[relation] * 100:.2f}%")

            # Print mean accuracy
            mean_accuracy = sum(correct_all) / len(correct_all)
            print(f"Mean Accuracy: {mean_accuracy * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")
            accuracy_by_relation["average"] = sum(correct_all) / len(correct_all)

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/embspatial_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved embspatial_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/metrics.json", "w") as f:
                json.dump(accuracy_by_relation, f, indent=2)
            print(f"Saved metrics.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dtype", type=str, default="torch.bfloat16")

    args = parser.parse_args()

    args.question_file = DATASETS["embspatial_val"]["data_path"]

    eval_model(args)
