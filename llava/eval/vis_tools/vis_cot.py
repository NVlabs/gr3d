import os, re, textwrap
import numpy as np
import supervision as sv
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
                test = (" ".join(cur + [w])).strip()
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
            # ------------------------------------------------------------------
            # Use supervision to annotate bounding boxes
            # ------------------------------------------------------------------
            xyxy = np.array(denormalized_box, dtype=np.float32)
            class_ids = np.array(list(range(len(xyxy))))

            # we don't need class_id/confidence here, just boxes
            detections = sv.Detections(xyxy=xyxy, class_id=class_ids, )

            corner_annotator = sv.RoundBoxAnnotator(thickness=2)
            # annotate expects an image-like object; we convert to ndarray
            annotated_frame = corner_annotator.annotate(
                scene=np.array(pil_image),
                detections=detections,
            )
            # convert back to PIL for the rest of the pipeline
            pil_image = Image.fromarray(annotated_frame)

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
                wrapped_fields[key] = wrap_text(
                    tmp_draw,
                    f"{key.upper()}: {text}",
                    caption_font,
                    max_text_width,
                )

            # Compute caption height
            bbox = caption_font.getbbox("Ay")
            line_height = bbox[3] - bbox[1]
            caption_height = (
                sum(len(lines) for lines in wrapped_fields.values()) * line_height + (len(wrapped_fields) + 1) * padding
            )

            # Make new canvas
            new_img = Image.new(
                "RGB",
                (pil_image.width, pil_image.height + caption_height),
                "white",
            )
            new_img.paste(pil_image, (0, 0))

            # Draw captions
            cap_draw = ImageDraw.Draw(new_img)
            y = pil_image.height + padding
            for key, lines in wrapped_fields.items():
                for line in lines:
                    cap_draw.text(
                        (padding, y),
                        line,
                        font=caption_font,
                        fill=color_map.get(key, "black"),
                    )
                    y += line_height
                y += padding // 2  # small gap between sections

            # Save
            out_path = f"{output_dir}/visualize/id={id}.png"
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            new_img.save(out_path)
