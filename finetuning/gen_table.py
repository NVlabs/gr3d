# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import os
import re

models = {
    "Llama3-full": "Llama-3-VILA1.5-8B-fix",
    "Qwen2-full": "qwen2-vl-7b-dynamic-pretrain_sft-20240908141045",
    "Qwen2-clean": "qwen2-7b-448-ft-sft-20241021125306",
}


def format_metric(value):
    """Format a metric to remove decimal if it's zero."""
    return f"{value:.1f}".rstrip("0").rstrip(".")


# Define parsing functions with exception handling for reading files
def parse_docvqa(log_file):
    """Parse DocVQA task log file to extract exact_match metric."""
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 10:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-8:]]
    for line in lines:
        if "anls" in line:
            match = re.search(r"anls\s*\|↑\s*\|([0-9.]+)", line)
            if match:
                value = float(match.group(1)) * 100  # Convert to percentage
                return value
    return None


def parse_ai2d(log_file):
    """Parse AI2D task log file to extract exact_match metric."""
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 10:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-8:]]
    for line in lines:
        if "exact_match" in line:
            match = re.search(r"exact_match\|↑\s*\|([0-9.]+)", line)
            if match:
                value = float(match.group(1)) * 100  # Convert to percentage
                return value
    return None


def parse_chartqa(log_file):
    """Parse ChartQA task log file to extract relaxed_overall metric."""
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 10:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-10:]]

    for line in lines:
        if "relaxed_overall" in line:
            match = re.search(r"relaxed_overall\s*\|↑\s*\|([0-9.]+)", line)
            if match:
                value = float(match.group(1)) * 100  # Convert to percentage
                return value
    return None


def parse_scienceqa(log_file):
    """Parse ScienceQA task log file to extract exact_match metric."""
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 10:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-8:]]

    for line in lines:
        if "exact_match" in line:
            match = re.search(r"exact_match\|↑\s*\|([0-9.]+)", line)
            if match:
                value = float(match.group(1)) * 100  # Convert to percentage
                return value
    return None


def parse_tallyqa(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 40:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-40:]]

    for line in lines:
        match = re.search(r"acc:\s+([\d.]+)", line)
        if match:
            return float(match.group(1)) * 100
    return None


def parse_pathvqa(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 10:
            return None, None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-10:]]

    yesorno_em, ff_em = None, None
    for line in lines:
        if "Exact Match" in line:
            if "Yes or No" in line:
                match = re.search(r"Exact Match:\s+([\d.]+)", line)
                if match:
                    yesorno_em = float(match.group(1)) * 100
            elif "Free-form" in line:
                match = re.search(r"Exact Match:\s+([\d.]+)", line)
                if match:
                    ff_em = float(match.group(1)) * 100
    if yesorno_em is not None and ff_em is not None:
        avg_em = (yesorno_em + ff_em) / 2
        formatted_result = f"{format_metric(round(yesorno_em, 1))}/{format_metric(round(ff_em, 1))}"
        return formatted_result, avg_em
    return None, None


def parse_pmcvqa(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 1:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-1:]]
    line = lines[0]
    match = re.search(r"Accuracy:\s+([\d.]+)", line)
    return float(match.group(1)) * 100 if match else None


def parse_nuscenes(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 1:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-1:]]
    line = lines[0]
    match = re.search(r"Overall ROUGE-L score \(F1\):\s+([\d.]+)", line)
    return float(match.group(1)) * 100 if match else None


def parse_alfred(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 1:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-1:]]
    line = lines[0]
    match = re.search(r"Overall ROUGE-L score \(F1\):\s+([\d.]+)", line)
    return float(match.group(1)) * 100 if match else None


def parse_aitz(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 1:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-1:]]
    line = lines[0]
    match = re.search(r"'type_acc':\s+([\d.]+)", line)
    return float(match.group(1)) * 100 if match else None


def parse_widgetcap(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 1:
            return None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-1:]]
    line = lines[0]
    match = re.search(r"Overall CIDEr score:\s+([\d.]+)", line)
    return float(match.group(1)) * 100 if match else None


def parse_refcoco(log_file):
    with open(log_file, "rb") as f:
        # Read the entire file as bytes and split by lines
        lines = f.readlines()
        if len(lines) < 40:
            return None, None
        # Decode each line, handling errors by replacing undecodable bytes
        lines = [line.decode("utf-8", errors="replace") for line in lines[-40:]]
    scores = []
    for line in lines:
        match = re.search(r"(refcoco|refcoco\+|refcocog) val:\s+([\d.]+)", line)
        if match:
            scores.append(float(match.group(2)))
    if len(scores) == 3:
        avg_score = sum(scores) / 3
        formatted_scores = "/".join(format_metric(round(score, 1)) for score in scores)
        return formatted_scores, avg_score
    return None, None


PARSE_FUNC = {
    "ai2d": parse_ai2d,
    "chartqa": parse_chartqa,
    "scienceqa": parse_scienceqa,
    "docvqa": parse_docvqa,
    "tallyqa": parse_tallyqa,
    "pathvqa": parse_pathvqa,
    "pmcvqa": parse_pmcvqa,
    "nuscenes": parse_nuscenes,
    "alfred": parse_alfred,
    "aitz": parse_aitz,
    "widgetcap": parse_widgetcap,
    "refcoco": parse_refcoco,
}


# function for fetching results for each (VE, LLM, task) configuration
def get_results(model, ve, llm, task):
    model = models[model]
    task = task.lower().replace("-", "").split("/")[0]
    task_name = task
    if task == "refcoco":
        task_name = "refcoco_train"
    if task == "chartqa":
        task_name = "chartqa_large"
    if task == "scienceqa":
        task_name = "scienceqa_fix"
    base_path = f"/home/shiyic/workspace/vila-new/srun_out/{model}/{task}"

    # Special case for Zero Shot
    if ve == "Zero Shot":
        log_file = f"{base_path}.log"
        if os.path.exists(log_file):
            parse_func = PARSE_FUNC.get(task.lower())
            if parse_func:
                performance = parse_func(log_file)
                if isinstance(performance, tuple):
                    raw, _ = performance
                else:
                    raw = performance
                if raw and isinstance(raw, str) == False:
                    raw = format_metric(round(raw, 1))
                return raw if raw else "-", None, None, None  # No LR values for zero shot
        return "-", None, None, None

    # Map VE and LLM to CKPT format
    ckpt_formats = {
        ("FT", "LoRA"): [f"s3-{task_name}_fft_vt_{{VT_LR}}_lora_llm_{{LLM_LR}}_1epoch_resize_bs64"],
        ("FT", "FT"): [f"s3-{task_name}_fft_vt_{{VT_LR}}_llm_{{LLM_LR}}_1epoch_resize_bs64"],
        ("LoRA", "LoRA"): [f"s3-{task_name}_lora_vt_{{VT_LR}}_llm_{{LLM_LR}}_1epoch_resize_bs64"],
        ("LoRA", "QLoRA"): [
            f"s3-{task_name}_lora_vt_{{VT_LR}}_llm_nf4_{{LLM_LR}}_1epoch_resize_bs64",
            f"s3-{task_name}_lora_vt_{{VT_LR}}_llm_nf4_{{LLM_LR}}_1epoch_nf4_resize_bs64",
        ],
        ("LN", "LoRA"): [
            f"s3-{task_name}_ln_vt_{{VT_LR}}_lora_llm_{{LLM_LR}}_1epoch_resize_bs64",
            f"s3-{task_name}_fft_vt_{{VT_LR}}_lora_llm_{{LLM_LR}}_1epoch_ln_resize_bs64",
        ],
        ("LN", "QLoRA"): [
            f"s3-{task_name}_ln_vt_{{VT_LR}}_lora_llm_nf4_{{LLM_LR}}_1epoch_resize_bs64",
            f"s3-{task_name}_fft_vt_{{VT_LR}}_lora_llm_nf4_{{LLM_LR}}_1epoch_ln_nf4_resize_bs64",
        ],
        ("F", "LoRA"): [f"s3-{task_name}_lora_llm_{{LLM_LR}}_1epoch_resize_bs64"],
        ("F", "QLoRA"): [
            f"s3-{task_name}_lora_llm_nf4_{{LLM_LR}}_1epoch_resize_bs64",
            f"s3-{task_name}_lora_llm_nf4_{{LLM_LR}}_1epoch_nf4_resize_bs64",
        ],
        ("FT", "F"): [f"s3-{task_name}_ft_vt_{{LLM_LR}}_1epoch_resize_bs64"],
        ("LN", "F"): [f"s3-{task_name}_ln_vt_{{LLM_LR}}_1epoch_resize_bs64"],
    }

    # MARS
    mars_config = [("FT", "LoRA"), ("FT", "FT"), ("LoRA", "LoRA"), ("LoRA", "QLoRA"), ("LN", "LoRA"), ("LN", "QLoRA")]

    highest_performance = None
    highest_raw = None
    best_vt_lr, best_llm_lr = None, None
    best_baseline_performance = None
    best_baseline_lr = None

    # Check if the combination exists in the map
    if (ve, llm) not in ckpt_formats:
        return None

    lr_values = ["1e-5", "2e-5", "5e-5", "1e-4", "2e-4", "5e-4", "1e-3"]
    # Iterate over possible values for VT_LR and LLM_LR
    for vt_lr in lr_values:  # Replace with actual VT_LR values
        for llm_lr in lr_values:  # Replace with actual LLM_LR values
            for ckpt_format in ckpt_formats[(ve, llm)]:
                ckpt_name = ckpt_format.format(VT_LR=vt_lr, LLM_LR=llm_lr)
                log_file = f"{base_path}/{ckpt_name}/{task}.log"

                if os.path.exists(log_file):
                    parse_func = PARSE_FUNC.get(task.lower())
                    if parse_func:
                        performance = parse_func(log_file)
                        if isinstance(performance, tuple):
                            raw, avg = performance  # Unpack non-avg and avg values
                        else:
                            raw = avg = performance
                        # Track the best baseline performance where ve_lr == llm_lr
                        if vt_lr == llm_lr:
                            if avg and (best_baseline_performance is None or avg > best_baseline_performance):
                                best_baseline_performance = avg
                                best_baseline_lr = vt_lr

                        if raw and (highest_performance is None or avg > highest_performance):
                            highest_performance = avg
                            highest_raw = raw
                            best_vt_lr, best_llm_lr = vt_lr, llm_lr

    # add * if best_vt_lr == best_llm_lr
    if highest_raw and isinstance(highest_raw, str) == False:
        highest_raw = format_metric(round(highest_raw, 1))

    improvement = ""
    if highest_raw and best_vt_lr == best_llm_lr and (ve, llm) in mars_config:
        highest_raw = f"*{highest_raw}"
    elif best_baseline_performance is not None and highest_performance is not None and best_vt_lr != best_llm_lr:
        relative_improvement = ((highest_performance - best_baseline_performance) / best_baseline_performance) * 100
        improvement = f"\\improve{{(+{round(relative_improvement, 1):.1f}\\%)}}" if relative_improvement > 0 else ""
    # Combine highest_raw and improvement if there's an improvement
    result_with_improvement = f"{highest_raw}{improvement}" if highest_raw else "-"
    print(f"{ve}, {llm}, {task}: {result_with_improvement}, {highest_performance}, {best_vt_lr}, {best_llm_lr}")
    print(f"Best baseline performance: {best_baseline_performance} with LR: {best_baseline_lr}")
    return (
        result_with_improvement if highest_raw else "-",
        highest_performance if highest_performance else "-",
        best_vt_lr if highest_performance else "-",
        best_llm_lr if highest_performance else "-",
    )


# List of tasks and configurations
tasks = ["TallyQA", "PathVQA", "PMC-VQA", "NuScenes", "ALFRED", "AITZ", "WidgetCap", "RefCOCO/+/g"]
# tasks = ["TallyQA", "PathVQA", "PMC-VQA", "NuScenes", "ALFRED", "AITZ", "WidgetCap"]
# tasks = ["AI2D", "ChartQA", "ScienceQA", "TallyQA", "PathVQA", "PMC-VQA", "NuScenes", "ALFRED", "AITZ", "WidgetCap", "RefCOCO/+/g"]
# tasks = ["AI2D", "ChartQA", "ScienceQA"]
# tasks = ["DocVQA"]

configurations = [
    ("FT", "FT"),
    ("LN", "LoRA"),
    ("LN", "QLoRA"),
    ("LoRA", "LoRA"),
    ("LoRA", "QLoRA"),
    ("FT", "LoRA"),
    ("F", "LoRA"),
    ("F", "QLoRA"),
    ("FT", "F"),
    ("LN", "F"),
]
params = {
    ("FT", "LoRA"): 6.1,
    ("FT", "FT"): 100,
    ("LoRA", "LoRA"): 0.96,
    ("LoRA", "QLoRA"): 0.96,
    ("LN", "LoRA"): 0.86,
    ("LN", "QLoRA"): 0.86,
    ("F", "LoRA"): 0.86,
    ("F", "QLoRA"): 0.86,
    ("FT", "F"): 5.6,
    ("LN", "F"): 0.36,
}


def get_table_wo_lr(model_name):
    # Initialize LaTeX table format with dynamic model name
    latex_table = (
        r"""
    \begin{table*}[!ht]
    \setlength{\tabcolsep}{6pt}
    \centering
    \caption{Results of """
        + model_name
        + r""" on all tasks using different fine-tuning strategies (BS=64, LoRA rank=16, 1 Epoch). Results obtained from applying a uniform learning rate on VE and LLM are marked with *. Relative improvement over uniform learning rate is marked in gray.}
    \resizebox{\linewidth}{!}{%
    \begin{tabular}{cc|"""
        + "c" * len(tasks)
        + r"|c}"
        + "\n"
        + r"\toprule"
    )
    # latex_table += "\n" + r"\multirow{2}{*}{\textbf{VE}} & \multirow{2}{*}{\textbf{LLM}} & " + " & ".join(f"\\textbf{{{task}}}" for task in tasks) + r" & \multirow{2}{*}{\#Params} \\"
    # latex_table += "\n" + r"\cline{3-" + str(2 + len(tasks)) + r"}" + "\n    "
    # latex_table += " & " * 2 + " & ".join([""] * len(tasks)) + r" & \\" + "\n" + r"\hline"
    # First row with "VE", "LLM", "Tasks", and "#Params"
    latex_table += (
        "\n"
        + r"\multirow{2}{*}{\textbf{VE}} & \multirow{2}{*}{\textbf{LLM}} & \multicolumn{"
        + str(len(tasks))
        + r"}{c|}{\textbf{Tasks}} & \multirow{2}{*}{\textbf{\#Params}} \\"
    )
    latex_table += "\n" + r"\cmidrule{3-" + str(2 + len(tasks)) + r"}" + "\n    "
    # Second row with individual task names
    latex_table += "\n" + r" &  & " + " & ".join(f"\\textbf{{{task}}}" for task in tasks) + r" & \\"
    latex_table += "\n" + r"\midrule"

    # Add Zero Shot row
    zero_shot_results = [get_results(model_name, "Zero Shot", "", task)[0] for task in tasks]  # Use non-avg for display
    latex_table += "\n" + r"\multicolumn{2}{c|}{Zero Shot} & " + " & ".join(zero_shot_results) + " & \\\\"

    # Fetch results for each configuration and populate rows
    for ve, llm in configurations:
        task_results = [get_results(model_name, ve, llm, task)[0] for task in tasks]  # Use non-avg for display
        latex_table += f"\n{ve} & {llm} & " + " & ".join(task_results) + f" & {params[(ve, llm)]} \\\\"
        # Add \hline after specific configurations for section separation
        if (ve, llm) in [("FT", "FT"), ("FT", "LoRA")]:
            latex_table += "\n" + r"\midrule"

    # Finalize the table with the bottom rule
    latex_table += (
        "\n"
        + r"\bottomrule"
        + "\n"
        + r"\end{tabular}%"
        + "\n"
        + r"}"
        + "\n"
        + r"\label{tab:results}"
        + "\n"
        + r"\end{table*}"
    )

    # Print out the generated LaTeX table code
    print(latex_table)


def get_table_w_lr(model_name):
    # Initialize LaTeX table format with dynamic model name
    latex_table = (
        r"""
    \begin{table*}[t]
    \setlength{\tabcolsep}{6pt}
    \centering
    \caption{Results of """
        + model_name
        + r""" on all tasks using different fine-tuning strategies (BS=64, LoRA rank=16, 1 Epoch). Results obtained from applying same learning rate on VE and LLM are marked with *.}
    \resizebox{0.96\linewidth}{!}{%
    \begin{tabular}{cc|"""
        + "c" * len(tasks)
        + r"|c}"
        + "\n"
        + r"\toprule"
    )
    # latex_table += "\n" + r"\multirow{2}{*}{\textbf{VE}} & \multirow{2}{*}{\textbf{LLM}} & " + " & ".join(f"\\textbf{{{task}}}" for task in tasks) + r" & \multirow{2}{*}{\#Params} \\"
    # latex_table += "\n" + r"\cline{3-" + str(2 + len(tasks)) + r"}" + "\n    "
    # latex_table += " & " * 2 + " & ".join([""] * len(tasks)) + r" & \\" + "\n" + r"\hline"

    # First row with "VE", "LLM", "Tasks", and "#Params"
    latex_table += (
        "\n"
        + r"\multirow{2}{*}{\textbf{VE}} & \multirow{2}{*}{\textbf{LLM}} & \multicolumn{"
        + str(len(tasks))
        + r"}{c|}{\textbf{Tasks}} & \multirow{2}{*}{\textbf{\#Params}} \\"
    )

    # Second row with individual task names
    latex_table += "\n" + r" &  & " + " & ".join(f"\\textbf{{{task}}}" for task in tasks) + r" & \\"
    latex_table += "\n" + r"\midrule"

    # Add Zero Shot row
    zero_shot_results = [get_results(model_name, "Zero Shot", "", task)[0] for task in tasks]
    latex_table += "\n" + r"\multicolumn{2}{c|}{Zero Shot} & " + " & ".join(zero_shot_results) + " & \\\\"

    # Fetch results for each configuration and populate rows
    for ve, llm in configurations:
        task_results = []
        for task in tasks:
            raw, avg, vt_lr, llm_lr = get_results(model_name, ve, llm, task)
            if raw != "-" and vt_lr is not None and llm_lr is not None:
                formatted_result = f"{raw} \\\\ \\textcolor{{gray}}{{\\tiny {vt_lr}, {llm_lr}}}"
            else:
                formatted_result = "-"
            task_results.append(formatted_result)
        latex_table += f"\n{ve} & {llm} & " + " & ".join(task_results) + " & 0 \\\\"

    # Finalize the table with the bottom rule
    latex_table += (
        "\n"
        + r"\bottomrule"
        + "\n"
        + r"\end{tabular}%"
        + "\n"
        + r"}"
        + "\n"
        + r"\label{tab:results}"
        + "\n"
        + r"\end{table*}"
    )

    # Print out the generated LaTeX table code
    print(latex_table)


# get_table_wo_lr("Qwen2-clean")
# get_table_wo_lr("Llama3-full")
get_table_wo_lr("Qwen2-full")
