"""
Standalone RefSpatial-Bench evaluation script using vLLM server.
Launches a vLLM server as a subprocess, waits for it to be ready,
then calls /v1/chat/completions via HTTP.

Example usage:
    python model_refspatial_vllm.py \
        --model-path Qwen/Qwen2.5-VL-7B-Instruct \
        --root-dir /path/to/RefSpatial-Bench \
        --output-dir ./output \
        --tensor-parallel-size 4
"""

import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import time
import urllib.request
from collections import defaultdict

import numpy as np
from PIL import Image
from termcolor import colored
from tqdm import tqdm


CATEGORIES = ["Location", "Placement", "Unseen"]


# ---------------------------------------------------------------------------
# vLLM server helpers
# ---------------------------------------------------------------------------

def wait_for_vllm_server(base_url, timeout_sec=300, poll_sec=2):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            req = urllib.request.Request(f"{base_url}/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    models = payload.get("data", [])
                    if len(models) > 0:
                        return models[0].get("id")
        except Exception:
            pass
        time.sleep(poll_sec)
    raise TimeoutError(f"Timed out waiting for vLLM server: {base_url}")


def encode_image_as_data_url(image_path):
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def call_chat_completions(base_url, model_id, image_path, prompt, max_tokens, temperature=0.0):
    image_data_url = encode_image_as_data_url(image_path)
    payload = {
        "model": model_id,
        "temperature": temperature,
        "max_tokens": int(max_tokens),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
    }

    url = f"{base_url}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from vLLM server")
        response_payload = json.loads(resp.read().decode("utf-8"))

    choices = response_payload.get("choices", [])
    if not choices:
        return ""
    return choices[0].get("message", {}).get("content", "")


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def read_mask(root_dir, category, mask_path):
    full_path = os.path.join(root_dir, category, mask_path)
    mask = np.array(Image.open(full_path)) / 255.0
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return (mask > 0).astype(np.uint8)


def text2pts(text, width=640, height=480, is_absolute=False):
    pattern = r"\(([-+]?\d+\.?\d*(?:,\s*[-+]?\d+\.?\d*)*?)\)"
    matches = re.findall(pattern, text)
    points = []

    for match in matches:
        vector = [float(n) if "." in n else int(n) for n in match.split(",")]
        if len(vector) == 2:
            x, y = vector
            if not is_absolute and (isinstance(x, float) or isinstance(y, float)):
                x = int(x * width)
                y = int(y * height)
            points.append((x, y))
        elif len(vector) == 4:
            x0, y0, x1, y1 = vector
            if not is_absolute:
                x0 = int(x0 * width)
                y0 = int(y0 * height)
                x1 = int(x1 * width)
                y1 = int(y1 * height)
            gy, gx = np.where(np.ones((y1 - y0, x1 - x0)))
            points.extend(list(np.stack([gx + x0, gy + y0], axis=1)))

    return np.array(points) if points else np.empty((0, 2), dtype=int)


def evaluate_answer(generated_text, gt_mask):
    try:
        points = text2pts(generated_text, gt_mask.shape[1], gt_mask.shape[0])
    except Exception as e:
        print(f"Failed to parse answer for '{generated_text}': {e}")
        return 0.0, False

    acc = 0.0
    if len(points) > 0:
        in_range = (
            (points[:, 0] >= 0) & (points[:, 0] < gt_mask.shape[1]) &
            (points[:, 1] >= 0) & (points[:, 1] < gt_mask.shape[0])
        )
        acc = np.concatenate([
            gt_mask[points[in_range, 1], points[in_range, 0]],
            np.zeros(points.shape[0] - in_range.sum()),
        ]).mean()
    return float(acc), True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def eval_model(args):
    base_url = f"http://{args.host}:{args.port}"

    # ---- Launch vLLM server ------------------------------------------------
    print(colored(f"Launching vLLM server: {args.model_path}", "cyan"))
    server_cmd = [
        "vllm", "serve", args.model_path,
        "--host", args.host,
        "--port", str(args.port),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--max-model-len", str(args.max_model_len),
        "--dtype", args.dtype,
        "--trust-remote-code",
    ]
    server_process = subprocess.Popen(server_cmd)

    try:
        print(colored(f"Waiting for vLLM server at {base_url} ...", "cyan"))
        model_id = wait_for_vllm_server(base_url, timeout_sec=args.server_timeout)
        print(colored(f"vLLM server ready. Model ID: {model_id}", "cyan"))

        # ---- Load data -----------------------------------------------------
        data_list = []
        for category in CATEGORIES:
            question_file = os.path.join(args.root_dir, category, "question.json")
            with open(question_file) as f:
                samples = json.load(f)
            for sample in samples:
                sample["category"] = category
            data_list.extend(samples)

        # ---- Inference -----------------------------------------------------
        answer_all = []
        for instance in tqdm(data_list, total=len(data_list)):
            img_file = os.path.join(args.root_dir, instance["category"], instance["rgb_path"])
            question = instance["prompt"] + " " + instance["suffix"]

            response = call_chat_completions(
                base_url, model_id, img_file, question,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )

            print(colored(question, "red", attrs=["bold"]))
            print(colored(response, "green", attrs=["bold"]))
            print(colored("-" * 100, "yellow", attrs=["bold"]))

            answer_all.append({
                "category": instance["category"],
                "object": instance["object"],
                "mask_path": instance["mask_path"],
                "rgb_path": instance["rgb_path"],
                "response": response,
            })

        # ---- Evaluate ------------------------------------------------------
        correct_all = []
        for instance in answer_all:
            mask = read_mask(args.root_dir, instance["category"], instance["mask_path"])
            acc, is_parsable = evaluate_answer(instance["response"].strip().lower(), mask)
            instance["correct"] = acc if is_parsable else 0.0
            correct_all.append(instance["correct"])

        counts_by_category = defaultdict(lambda: {"correct": 0.0, "total": 0})
        for instance in answer_all:
            cat = instance["category"]
            counts_by_category[cat]["correct"] += instance["correct"]
            counts_by_category[cat]["total"] += 1

        accuracy_by_category = {k: v["correct"] / v["total"] for k, v in counts_by_category.items()}
        accuracy_by_category["mean"] = sum(correct_all) / len(correct_all) if correct_all else 0.0

        print("\nAccuracy by category:")
        for cat, v in counts_by_category.items():
            acc = v["correct"] / v["total"]
            print(f"  {cat}: {acc * 100:.2f}%  ({v['correct']:.1f} / {v['total']})")
        print(f"  Mean: {accuracy_by_category['mean'] * 100:.2f}%  ({sum(correct_all):.1f} / {len(correct_all)})")

        # ---- Save results --------------------------------------------------
        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)

        out_json = os.path.join(output_dir, "refspatial_output.json")
        with open(out_json, "w") as f:
            json.dump(answer_all, f, indent=2)
        print(f"Saved {out_json}")

        acc_json = os.path.join(output_dir, "refspatial_accuracy.json")
        with open(acc_json, "w") as f:
            json.dump(accuracy_by_category, f, indent=2)
        print(f"Saved {acc_json}")

    finally:
        print(colored("Shutting down vLLM server ...", "cyan"))
        server_process.terminate()
        server_process.wait()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on RefSpatial-Bench using a vLLM server")
    parser.add_argument("--model-path", type=str, required=True,
                        help="HuggingFace model ID or local path (e.g. Qwen/Qwen2.5-VL-7B-Instruct)")
    parser.add_argument("--root-dir", type=str,
                        default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/benchmarks/RefSpatial-Bench")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32", "auto"])
    parser.add_argument("--server-timeout", type=int, default=300,
                        help="Seconds to wait for vLLM server to become ready")
    args = parser.parse_args()

    eval_model(args)
