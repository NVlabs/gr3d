import json
import os

from typing import Iterable, List, Sequence, Tuple, Union, Optional
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Box = Union[
    Sequence[float],                  # [x1, y1, x2, y2] or [x, y, w, h]
    dict                              # {"x1":..., "y1":..., "x2":..., "y2":...} or {"x":..., "y":..., "w":..., "h":...}
]


def _to_xyxy(box: Box, fmt: str = "xyxy") -> Tuple[float, float, float, float]:
    """
    Convert a box into (x1, y1, x2, y2).
    fmt:
      - "xyxy": box is [x1,y1,x2,y2] (or dict with x1,y1,x2,y2)
      - "xywh": box is [x,y,w,h] (or dict with x,y,w,h), where (x,y) is top-left
    """
    if isinstance(box, dict):
        if fmt == "xyxy":
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        elif fmt == "xywh":
            x, y, w, h = box["x"], box["y"], box["w"], box["h"]
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            raise ValueError(f"Unknown fmt: {fmt}")
        return float(x1), float(y1), float(x2), float(y2)

    if len(box) != 4:
        raise ValueError(f"Box must have 4 values, got: {box}")
    a, b, c, d = [float(v) for v in box]
    if fmt == "xyxy":
        return a, b, c, d
    if fmt == "xywh":
        return a, b, a + c, b + d
    raise ValueError(f"Unknown fmt: {fmt}")


def draw_boxes_and_sentence(
    img: Image.Image,
    boxes: Sequence[Box],
    sentence: str,
    *,
    box_format: str = "xyxy",                 # "xyxy" or "xywh"
    labels: Optional[Sequence[str]] = None,   # optional label per box
    colors: Optional[Sequence[Tuple[int,int,int]]] = None,  # optional RGB per box
    width: int = 3,                           # rectangle line width
    text_pad: int = 12,                       # padding inside the text area
    text_area_ratio: float = 0.35,            # text area height = max(min_px, int(H*ratio))
    min_text_area_px: int = 200,
    font_path: Optional[str] = None,
    font_size: int = 22,
    sentence_color: Tuple[int,int,int] = (0, 0, 0),
    bg_color: Tuple[int,int,int] = (255, 255, 255),
) -> Image.Image:
    """
    Returns a new PIL image:
      - draws boxes on the original image
      - appends a white area under it and renders `sentence` there
    """
    if img.mode != "RGB":
        base = img.convert("RGB")
    else:
        base = img.copy()

    W, H = base.size

    # Choose font
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    # Text area
    text_h = max(min_text_area_px, int(H * text_area_ratio))
    out = Image.new("RGB", (W, H + text_h), bg_color)
    out.paste(base, (0, 0))

    draw = ImageDraw.Draw(out)

    # Default colors if not provided
    if colors is None:
        # A simple repeating palette (RGB)
        palette = [
            (255, 0, 0), (0, 170, 0), (0, 90, 255), (255, 140, 0),
            (170, 0, 255), (0, 170, 170), (255, 0, 170), (120, 120, 0),
        ]
        colors = [palette[i % len(palette)] for i in range(len(boxes))]
    else:
        colors = list(colors)
        if len(colors) < len(boxes):
            colors = colors + [colors[-1]] * (len(boxes) - len(colors))

    # Draw boxes + optional labels
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = _to_xyxy(box, fmt=box_format)

        # clip to image bounds
        x1 = max(0.0, min(float(W - 1), x1))
        y1 = max(0.0, min(float(H - 1), y1))
        x2 = max(0.0, min(float(W - 1), x2))
        y2 = max(0.0, min(float(H - 1), y2))

        # ensure proper ordering
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        color = colors[i]
        # rectangle
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

        # label
        if labels is not None and i < len(labels) and labels[i]:
            label = str(labels[i])
            # label background box
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            pad = 4
            lx1, ly1 = x1, max(0, y1 - th - 2 * pad)
            lx2, ly2 = x1 + tw + 2 * pad, ly1 + th + 2 * pad
            draw.rectangle([lx1, ly1, lx2, ly2], fill=color)
            draw.text((lx1 + pad, ly1 + pad), label, font=font, fill=(255, 255, 255))

    # Draw sentence in appended area (wrapped)
    text_top = H
    text_left = text_pad
    text_right = W - text_pad
    max_width_px = max(50, text_right - text_left)

    # wrap by estimating average char width
    # (works well enough for typical captions)
    sample = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    bbox = draw.textbbox((0, 0), sample, font=font)
    avg_char_w = max(6, (bbox[2] - bbox[0]) / max(1, len(sample)))
    wrap_cols = max(10, int(max_width_px / avg_char_w))
    wrapped = textwrap.fill(sentence, width=wrap_cols)

    # vertically center-ish within the text area
    tb = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=6)
    text_block_h = tb[3] - tb[1]
    y = text_top + max(text_pad, (text_h - text_block_h) // 2)

    draw.multiline_text(
        (text_left, y),
        wrapped,
        font=font,
        fill=sentence_color,
        spacing=6,
        align="left",
    )

    return out

# load
JSON_PATH = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/Aero/external/Grounded-SAM-2/output/roborefer_3d_v0_llm_reprocessed_anjie_collected.json"
MEDIA_PATH = "/lustre/fsw/portfolios/nvr/projects/nvr_lpr_nvgptvision/datasets/Aero_v0/RefSpatial/3D/image"

SAVE_PATH = "/home/anchiehc/project/SpatialAgents/RVILA/runs/vis/corpus_correctness"

with open(JSON_PATH, "r") as f:
    data = json.load(f)

image_count = 0
for item in data:
    image_path = os.path.join(MEDIA_PATH, item["image"])
    if not os.path.exists(image_path):
        print(f"Image {image_path} does not exist")
        continue
    image = Image.open(image_path)

    instructions = item["conversations"][0]["value"].split("\nQuestion:")[1]
    bboxes = item["bbox"]


    out = draw_boxes_and_sentence(
        image,
        bboxes,
        instructions,
        box_format="xyxy",
        width=4,
    )

    out.save(os.path.join(SAVE_PATH, f"{image_count:03d}_{item['image']}"))

    image_count += 1
    if image_count > 200:
        break
