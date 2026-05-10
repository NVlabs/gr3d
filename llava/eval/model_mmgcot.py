import argparse
import itertools
import json
import os
import re
from collections import defaultdict

import PIL
import torch
from datasets import load_dataset
from termcolor import colored
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.utils import distributed as dist
from difflib import SequenceMatcher


def is_same_word_fuzzy(a, b, threshold=0.9):
    ratio = SequenceMatcher(None, a.lower().replace(" ", ""), b.lower().replace(" ", "")).ratio()
    return ratio >= threshold


def calculate_iou(bbox1, bbox2):
    # 提取坐标
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # 计算交集区域的坐标
    x_inter1 = max(x1, x2)
    y_inter1 = max(y1, y2)
    x_inter2 = min(x1 + w1, x2 + w2)
    y_inter2 = min(y1 + h1, y2 + h2)

    # 计算交集面积
    inter_area = max(0, x_inter2 - x_inter1) * max(0, y_inter2 - y_inter1)

    # 计算并集面积
    bbox1_area = w1 * h1
    bbox2_area = w2 * h2
    union_area = bbox1_area + bbox2_area - inter_area

    # 计算 IoU
    iou = inter_area / union_area if union_area != 0 else 0

    return iou


def parse_all_bboxes(bbox_str):
    if bbox_str is None:
        return [[0, 0, 0, 0]]

    matches = re.findall(r"\[([0-9., ]+)\]", bbox_str)
    results = []

    for m in matches:
        try:
            coords = [float(x) for x in m.split(",")]
            if len(coords) == 4:
                results.append(coords)
        except:
            continue

    return results if results else [[0, 0, 0, 0]]


def parse_bbox(bbox_str):
    # 将字符串解析为数值列表
    if bbox_str is None:
        return [0, 0, 0, 0]
    coord_match = re.search(r"\[([0-9., ]+)\]", bbox_str)
    print(coord_match)
    if coord_match:
        coord_match = coord_match.group(0)
    else:
        coord_match = bbox_str
    try:
        result = [float(x) for x in coord_match[1:-1].split(",")]
        if len(result) < 4:
            return [0, 0, 0, 0]
        return result
    except:
        return [0, 0, 0, 0]


def count_above_margin(lst, margin=0.5):
    return sum(1 for num in lst if num > margin)


def compute_center_accuracy(box1, box2):
    """
    Compute if the center point of box 2 is within box 1.

    Parameters:
    - box1 (list of float): Bounding box [x_min, y_min, x_max, y_max].
    - box2 (list of float): Bounding box [x_min, y_min, x_max, y_max].

    Returns:
    - bool: True if the center point of box 2 is within box 1, False otherwise.
    """
    # Compute the center point of box 2
    center_x = (box2[0] + box2[2]) / 2
    center_y = (box2[1] + box2[3]) / 2

    # Check if the center point is within box 1
    return box1[0] <= center_x <= box1[2] and box1[1] <= center_y <= box1[3]


def parse_last_bbox(bbox_str):
    if bbox_str is None:
        return [0, 0, 0, 0]

    matches = re.findall(r"\[([0-9., ]+)\]", bbox_str)
    if not matches:
        return [0, 0, 0, 0]

    last = matches[-1]  # get the last match
    try:
        coords = [float(x) for x in last.split(",")]
        if len(coords) == 4:
            return coords
        else:
            return [0, 0, 0, 0]
    except:
        return [0, 0, 0, 0]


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

    # prepare data
    data_list = []
    data_path_dict = {
        "attributes": "/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/data/MM-GCoT/test/CoP_dataset_attributes_test.json",
        "judge": "/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/data/MM-GCoT/test/CoP_dataset_judge_test.json",
        "things": "/lustre/fs12/portfolios/nvr/projects/nvr_lpr_nvgptvision/users/anchiehc/project/SpatialAgents/data/MM-GCoT/test/CoP_dataset_things_test.json",
    }
    for split in ["attributes", "judge", "things"]:
        with open(data_path_dict[split], "r") as f:
            sub_data = json.load(f)
        for item in sub_data:
            item["question_type"] = split
            data_list.append(item)

    data_list = data_list[global_rank::world_size]

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []
        gt_box = parse_bbox(instance["coordinate"])

        # prepare image
        image_path = os.path.join(args.image_dir, instance["img"])
        image = PIL.Image.open(image_path)
        contents.append(image)

        contents.append(instance["question"])
        use_cot = True

        response, cot_full_output = model.generate_content(
            contents,
            generation_config=generation_config,
            streaming_cot=use_cot,
            append_cot_prefix=use_cot,
            cot_return_full_output=True,
        )
        if response == "":
            response = model.generate_content(
                contents, generation_config=generation_config, streaming_cot=False, append_cot_prefix=False
            )
            pred_box = [0, 0, 0, 0]
        else:
            response = response.replace(".", "").lower()
            parsed_pred_boxes = parse_all_bboxes(cot_full_output)

            # xyxy to xywh
            pred_boxes = []
            for pred_box in parsed_pred_boxes:
                pred_box = [pred_box[0], pred_box[1], pred_box[2] - pred_box[0], pred_box[3] - pred_box[1]]
                pred_boxes.append(pred_box)

            # use the pred_box with the highest iou with the gt_box
            best_iou = 0
            best_pred_box = [0, 0, 0, 0]
            for pred_box in pred_boxes:
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_box = pred_box
            pred_box = best_pred_box

        response = response.replace(".", "").lower()
        answer = instance["answer"].lower()
        instance["response"] = response
        answer_all.append(
            {
                "question_type": instance["question_type"],
                "question": instance["question"],
                "answer": answer,
                "response": response,
                "pred_box": pred_box,
                "gt_box": gt_box,
                "iou": calculate_iou(pred_box, gt_box),
                "center_acc": (calculate_iou(pred_box, gt_box) > 0.5),
                "correct": (response == answer) or (response in answer) or (answer in response) or (is_same_word_fuzzy(response, answer)),
            }
        )

        print(colored(instance["question"], "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(answer, "blue", attrs=["bold"]))
        print(colored(f"pred_box: {pred_box}", "yellow", attrs=["bold"]))
        print(colored(f"gt_box: {gt_box}", "magenta", attrs=["bold"]))
        print(colored(f"iou: {calculate_iou(pred_box, gt_box)}", "cyan", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)
        if dist.is_main():
            answer_all = list(itertools.chain(*answer_all))
            print(len(answer_all))

            correct_all = []
            iou_all = []
            center_acc_all = []
            for instance in answer_all:
                correct_all.append(instance["correct"])
                iou_all.append(instance["iou"])
                center_acc_all.append(instance["center_acc"])

            # Step 1: Gather correct counts and totals
            counts_by_question_type = defaultdict(lambda: {"correct": [], "iou": [], "center_acc": [], "total": 0})
            for instance in answer_all:
                question_type = instance["question_type"]
                counts_by_question_type[question_type]["correct"].append(instance["correct"])
                counts_by_question_type[question_type]["iou"].append(instance["iou"])
                counts_by_question_type[question_type]["center_acc"].append(instance["center_acc"])
                counts_by_question_type[question_type]["total"] += 1

            # Step 3: Pretty print
            metric_by_question_type = {}
            print("Results by question type:\n")
            for question_type, stats in counts_by_question_type.items():
                correct_answer = stats["correct"]
                IoUs = stats["iou"]
                center_accuracy = stats["center_acc"]
                total = stats["total"]

                CR = CM = WR = 0
                for acc, center in zip(correct_answer, center_accuracy):
                    if acc == 1 and center == 1:
                        CR += 1
                    elif acc == 1 and center == 0:
                        CM += 1
                    elif acc == 0 and center == 1:
                        WR += 1

                acc_percent = sum(correct_answer) / len(correct_answer) * 100
                rec_acc = count_above_margin(IoUs) / len(IoUs) * 100
                consistency = CR / (CR + CM + WR) * 100 if (CR + CM + WR) > 0 else 0

                print(f"{question_type}")
                print("-" * len(question_type))
                print(f"  Accuracy:           {acc_percent:6.2f}%")
                print(f"  REC Acc@0.5:        {rec_acc:6.2f}%")
                print(f"  Consistency:        {consistency:6.2f}%")
                print(f"  Total samples:      {total}")
                print()
                metric_by_question_type[question_type] = {
                    "accuracy": acc_percent,
                    "rec_acc": rec_acc,
                    "consistency": consistency,
                    "total": total,
                }

            # get average metrics by directly averaging the metrics
            average_metrics = {
                "accuracy": sum(metric["accuracy"] for metric in metric_by_question_type.values()) / len(metric_by_question_type),
                "rec_acc": sum(metric["rec_acc"] for metric in metric_by_question_type.values()) / len(metric_by_question_type),
                "consistency": sum(metric["consistency"] for metric in metric_by_question_type.values()) / len(metric_by_question_type),
            }
            print("Average metrics:")
            print(f"  Accuracy:           {average_metrics['accuracy']:6.2f}%")
            print(f"  REC Acc@0.5:        {average_metrics['rec_acc']:6.2f}%")
            print(f"  Consistency:        {average_metrics['consistency']:6.2f}%")
            print()

            # combine metric_by_question_type and average_metrics into one dictionary
            all_metrics = {**metric_by_question_type, **average_metrics}

            # save instance to json
            output_dir = os.path.expanduser(args.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/sat_output.json", "w") as f:
                json.dump(answer_all, f, indent=2)
            print(f"Saved sat_output.json to {output_dir}")

            # save accuracy to json
            with open(f"{output_dir}/mmgcot_accuracy.json", "w") as f:
                json.dump(all_metrics, f, indent=2)
            print(f"Saved mmgcot_accuracy.json to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--image-dir",
        type=str,
        default="/lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/data/RVILA-data/region-captioning/RegionGPT/images/",
    )
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/eval/rvila-dev-Apr13-all/blink",
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dtype", type=str, default="torch.bfloat16")
    args = parser.parse_args()


    eval_model(args)
