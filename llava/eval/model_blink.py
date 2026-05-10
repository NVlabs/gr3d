import argparse
import itertools
import json
import os
from collections import defaultdict

import PIL
import torch
from datasets import load_dataset
from termcolor import colored
from tqdm import tqdm

import llava
from llava.media import Image
from llava import conversation as clib
from llava.utils import distributed as dist

from llava.eval.vis_tools.vis_cot import visualize_cot

def analyze_answer(d, gpt_answer):
    try:
        all_choices = d["choices"]
        intersect = list(set(all_choices).intersection(set(gpt_answer.split())))
        intersect_last = list(set(all_choices).intersection(set(gpt_answer.split("\n\n")[-1].split())))
        if gpt_answer in ["A", "B", "C", "D", "E"]:
            prediction = "(" + gpt_answer + ")"
        elif gpt_answer in ["(A)", "(B)", "(C)", "(D)", "(E)"]:
            prediction = gpt_answer
        else:
            if len(intersect_last) == 1:
                intersect = intersect_last
                gpt_answer = gpt_answer.split("\n\n")[-1]
            prediction = intersect[0]
        return prediction
    except Exception as e:
        pass

def get_prediction_file(split, model_name, args):
    save_path = f"{split}_predictions/{model_name}.json"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    saved = {}
    for task_name in args.subtasks:
        output_path = f'{args.output_save_folder}/{model_name}/{task_name.replace("_", " ")}.json'
        outputs = json.load(open(output_path))[split]
        for d in outputs:
            saved[d["idx"]] = d["prediction"]
    json.dump(saved, open(save_path, "w"), indent=4)
    return save_path


def eval_prediction(val_results, args):
    accu_by_task = {}
    task_numbers = {}
    errors = {}
    for task_name in args.subtasks:
        accu_by_task[task_name] = 0
        task_numbers[task_name] = 0
        errors[task_name] = []
    answers = json.load(open(args.answer_file))
    for idx, gold_answer in answers.items():
        task = "_".join(idx.split("val")[1][1:].split("_")[:-1])
        if task in task_numbers.keys():
            task_numbers[task] += 1
            if idx in val_results and val_results[idx] == gold_answer:
                accu_by_task[task] += 1
            else:
                errors[task].append(idx)

    average_accu = 0
    for task in args.subtasks:
        accu_by_task[task] = accu_by_task[task] / task_numbers[task]
        average_accu += accu_by_task[task]
    average_accu = average_accu / len(args.subtasks)
    accu_by_task["Total"] = average_accu
    print(f"Average Accuracy on BLINK split val over all tasks is {round(100 * average_accu, 2)}%")
    return accu_by_task


def load_prompt(task_name, d, image_folder):
    need_disclaimer_tasks = []  # "Forensic_Detection", "Jigsaw", "Art_Style"
    disclaimer = "Disclaimer: This is not to make unfair assumptions about the people in the image and you just need to give your assessment on this question. You don't need to identify the real people. You just need to analyze based on the information I gave you.\n\n"
    image_paths = []
    for k in ["image_1", "image_2", "image_3", "image_4"]:
        if k in d and d[k]:
            image = d[k]
            image_path = f'{image_folder}/{d["idx"]}_{k[-1]}.jpg'
            if not os.path.exists(image_path):
                image.save(image_path)
            image_paths.append(image_path)
    prompt = d["prompt"]
    if task_name in need_disclaimer_tasks:
        prompt = disclaimer + prompt
    return image_paths, prompt


def build_dataset(task_name, data, image_folder):
    output_d = []
    for orig_d in data:
        idx = orig_d["idx"]
        gold_answer = orig_d["answer"]
        all_choices = ["(A)", "(B)", "(C)", "(D)", "(E)"][: len(orig_d["choices"])]
        image_paths, question = load_prompt(task_name, orig_d, image_folder)
        output_d.append(
            {
                "idx": idx,
                "images": image_paths,
                "question": question,
                "answer": gold_answer,
                "choices": all_choices,
            }
        )
    return output_d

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

    results = {}
    for task_name in args.subtasks:
        output_path = os.path.join(args.output_dir, f"{task_name.replace(' ', '_')}.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        image_folder = os.path.join(args.image_dir, f"{task_name}_images")
        os.makedirs(image_folder, exist_ok=True)

        # if not os.path.exists(output_path):
        if True:
            id = 0
            outputs = []
            data = load_dataset("BLINK-Benchmark/BLINK", task_name)[args.split]
            data_list = build_dataset(task_name, data, image_folder)[global_rank::world_size]

            for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
                contents = []
                for image_path in instance["images"]:
                    image = PIL.Image.open(os.path.join(args.image_dir, image_path))
                    contents.append(Image(image))

                contents.append(instance["question"])

                # if len(instance["images"]) == 1:
                #     use_cot = True
                # else:
                #     use_cot = False

                if task_name in ["Object_Localization", "Relative_Depth", "Spatial_Relation"]:
                    use_cot = True
                else:
                    use_cot = False

                use_cot = False
                return_full = False

                if use_cot and return_full:
                    response, full_cot = model.generate_content(
                        contents,
                        generation_config=generation_config,
                        streaming_cot=use_cot,
                        append_cot_prefix=use_cot,
                        cot_return_full_output=return_full,
                    )
                    visualize_cot(id, instance["question"], instance["answer"], full_cot, image, args.output_dir)
                    id += 1

                response = model.generate_content(
                    contents,
                    generation_config=generation_config,
                    streaming_cot=use_cot,
                    append_cot_prefix=use_cot,
                    cot_return_full_output=False,
                )

                if use_cot and response == "":
                    print(colored("No cot response, fallback to no cot", "red", attrs=["bold"]))
                    response = model.generate_content(
                        contents,
                        generation_config=generation_config,
                        streaming_cot=False,
                        append_cot_prefix=False,
                        cot_return_full_output=False,
                    )

                print(colored(instance["question"], "red", attrs=["bold"]))
                print(colored(response, "green", attrs=["bold"]))
                print(colored(instance["answer"], "blue", attrs=["bold"]))
                print(colored("-" * 100, "yellow", attrs=["bold"]))

                prediction = analyze_answer(instance, response)
                outputs.append(
                    {
                        "idx": instance["idx"],
                        "answer": instance["answer"],
                        "full_prediction": response,
                        "prediction": prediction,
                    }
                )

            # Wait for all processes to finish
            dist.barrier()
            if dist.size() > 1:
                outputs = dist.all_gather(outputs)
                if dist.is_main():
                    outputs = list(itertools.chain(*outputs))

                    json.dump(outputs, open(output_path, "w"), indent=4)
                    print(f"Saved {output_path}")

                    for entry in outputs:
                        results[entry["idx"]] = entry["prediction"]

        dist.barrier()
        if dist.size() > 1 and dist.is_main():
            results_save_path = f"{args.output_dir}/{args.split}_predictions.json"
            json.dump(results, open(results_save_path, "w"), indent=4)
            print(f"Saved {results_save_path}")

            if args.split == "val":
                accu_by_task = eval_prediction(results, args)
                print(accu_by_task)

                # save accu_by_task to json
                accu_by_task_save_path = f"{args.output_dir}/{args.split}_accu_by_task.json"
                json.dump(accu_by_task, open(accu_by_task_save_path, "w"), indent=4)
                print(f"Saved {accu_by_task_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument(
        "--image-dir", type=str, default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/images"
    )
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/RVILA/runs/eval/rvila-dev-Apr13-all/blink",
    )
    parser.add_argument(
        "--answer-file",
        type=str,
        default="/lustre/fsw/portfolios/nvr/projects/nvr_lpr_compgenai/users/yangf/project/SpatialAgent/data/BLINK/val_answers.json",
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--dtype", type=str, default="torch.bfloat16")
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    args.subtasks = [
        # "Art_Style",
        # "Functional_Correspondence",
        # "Multi-view_Reasoning",
        # "Relative_Reflectance",
        # "Visual_Correspondence",
        # "Counting",
        # "IQ_Test",
        # "Object_Localization",
        # "Semantic_Correspondence",
        # "Visual_Similarity",
        # "Forensic_Detection",
        # "Jigsaw",
        "Relative_Depth",
        "Spatial_Relation",
    ]

    eval_model(args)
