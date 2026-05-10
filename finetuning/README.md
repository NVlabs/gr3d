# VILA Fine-Tuning Instructions

VILA provides an out-of-the-box fine-tuning solution. Before running the training scripts, all you need to do is preparing your data. Below we first give instructions on how to prepare the data and then example scripts for training VILA.

## Data Preparation

### Single-Image Dataset

If you want to add a single-image QA dataset, the dataset should be organized in the following structure

```bash
/dataset/vila-dataset/sample-qa:
.
├── dataset.json
└── images
    ├── 1.jpg
    ├── 2.jpg
    └── ......
```

where the `dataset.json` is formatted to

```json
[
    {
        "image": "images/1.jpg",
        "conversations": [
            {
                "from": "human",
                "value": "What can you see in the image?"
            },
            {
                "from": "gpt",
                "value": "In the center of the image, I can see..."
            }
        ]
    },
    {
        "image": "images/2.jpg",
        "conversations": [
            {
                "from": "human",
                "value": "How many chairs are there in the image?"
            },
            {
                "from": "gpt",
                "value": "There are totally 3 chairs..."
            }
        ]
    },
    # more data
]
```

Note that the `image` field should contain the **relative path** to the image under its root folder. The `conversations` field is a list that includes single or multi-round conversations. If you do not append the `<image>` tag specifically, VILA will automatically append one at the beginning.

Once you have the JSON file, you can add this dataset to `llava/data/registry/datasets/default.yaml` by adding an entry as follows:

```yaml
<dataset_name>:
    _target_: llava.data.LLaVADataset
    data_path: <path_to_json_file>
    media_dir: <image_root_folder_path>
```

For above QA dataset example, the entry information will be look like

```yaml
SampleQA:
    _target_: llava.data.LLaVADataset
    data_path: /dataset/vila-dataset/sample-qa/dataset.json
    media_dir: /dataset/vila-dataset/sample-qa
```

### Multi-Image Dataset

For multi-image dataset, everything is the same as single-image dataset except for the `image` field in each conversation in the json file, which should be a list of the paths to the multiple images instead of a string containing the path to the single image. The json file should look like:

```json
[
    {
        "image": [
            "images/1_1.jpg",
            "images/1_2.jpg",
            "images/1_3.jpg",
        ]
        "conversations": [
            {
                "from": "human",
                "value": "What can you see in these three images?"
            },
            {
                "from": "gpt",
                "value": "In the center of the image, I can see..."
            }
        ]
    },
    # more data
]
```

Note that in the current version of VILA training pipeline, it will automatically append all the images to the beginning of the conversation when loading multi-image data.

### Video Dataset

For video dataset, the file structure is similar

```bash
/dataset/vila-dataset/sample-qa:
.
├── dataset.json
└── videos
    ├── 1.mp4
    ├── 2.mp4
    └── ......
```

and the `dataset.json` will be look like

```json
[
    {
        "video": "videos/1.mp4",
        "conversations": [
            {
                "from": "human",
                "value": "Explain the video's components, including its characters, setting, and plot."
            },
            {
                "from": "gpt",
                "value": "The video sequence commences with a white screen that transitions"
            }
        ]
    }
    # more video data
]

```

```yaml
SampleVideo:
    _target_: llava.data.LLaVADataset
    data_path: /dataset/vila-dataset/sample-video/dataset.json
    media_dir: /dataset/vila-dataset/sample-video
    is_video: true
```

## Launch Training

Now you are ready to go! Simple run the training script with the dataset you would like to train on indicated in the script. Dataset names are concatenated with `+`. For example, if you train on three datasets, then the script looks like this:

```bash
# reduce the global bs or increase the accum steps if facing OOM issues
DEFAULT_RUN_NAME="NVILA-Lite-8B-finetune-trial" \
DEFAULT_GLOBAL_TRAIN_BATCH_SIZE=64 \
DEFAULT_GRADIENT_ACCUMULATION_STEPS=2 \
    bash scripts/NVILA-Lite/sft.sh \
        Efficient-Large-Model/NVILA-Lite-8B \
        SampleQA
```

if you have multiple datasets to finetune, you can concatenate them with `+` such as

```bash
DEFAULT_RUN_NAME="NVILA-Lite-8B-finetune-trial" \
DEFAULT_GLOBAL_TRAIN_BATCH_SIZE=64 \
DEFAULT_GRADIENT_ACCUMULATION_STEPS=2 \
    bash scripts/NVILA-Lite/sft.sh \
        Efficient-Large-Model/NVILA-Lite-8B \
        SampleQA+SampleVideo+SampleOCR
```

Now you can see the loss curve and the checkpoints will be saved at `runs/train/NVILA-Lite-8B-finetune-trial`.

## LoRA finetuning Guides

This part is under development. Feel free to contact [Ligeng Zhu](ligengz@nvidia.com) / [Rohan Gulati](rgulati@nvidia.com) if you have any questions.

## Options

We provide many different options for fine-tuning the model (in all cases the `mm_projector` is full fine-tuned):
| VE | LLM | Scripts |
|---------|------|---------------------------------|
|FT |FT |srun_fft_grouped |
| |Fine-tune Both Modules| |
|LoRA |LoRA |srun_lora_vt_llm_grouped |
|LoRA |QLoRA |srun_lora_vt_llm_grouped_nf4 |
|LN |LoRA |srun_ln_vt_lora_llm_grouped |
|LN |QLoRA |srun_ln_vt_lora_llm_grouped_nf4 |
|FT |LoRA |srun_fft_vt_lora_llm_grouped |
| |Fine-tune Single Modules| |
|F |LoRA |srun_lora_llm |
|F |QLoRA |srun_lora_llm_nf4 |
|FT |F |srun_fft_vt |
|LN |F |srun_ln_vt |

Examples for using these scripts can be found in `${VILA_HOME}/finetuning/finetune_all_ft.sh`

## Finetuning Launch Command

To run one of the above finetuning methods from the VILA home drectiory, please follow the below template

```bash
bash finetuning/srun/${SCRIPT}.sh ${TASK} ${NUM_EPOCHS} ${LLM_LR} ${VE_LR} ${SUFFIX} ${MODEL_PATH} ${VERSION} ${CONV_MODE} ${RANK}
```

* **SCRIPT**: Script ID as specified in the above PEFT strategy table
* **TASK**: Finetuning dataset ID as listed in the dataset registry .yaml file under `llava/data/registry/datasets/`. Here the paths to media files and LLaVa-formatted captions can be specified
* **NUM_EPOCHS**: Number of training epochs for above dataset
* **LLM_LR**: LLM Learning Rate
* **VE_LR**: Vision Encoder Learning Rate
* **SUFFIX**: Label to distinguish a particular finetuning job or checkpoint
* **MODEL_PATH**: Path to Pre-trained Base Model
* **VERSION**: NVILA Variant for tailoring finetuning configuration. **Options**: (standard, lite, video)
    * **standard**: NVILA-8B, NVILA-15B
    * **lite**: NVILA-8B-Lite, NVILA-15B-Lite
    * **video**: NVILA-8B-Video
* **CONV_MODE**: LLM Conversation Mode
* **RANK**: Rank for LoRA (only needed for scripts runs involving LoRA)
### Example

To finetune NVILA-8B-Lite with Youcook2 for 1 epoch using Layer Normalization on the Vision Encoder and LoRA (rank: 16) on the LLM with learning rates of 1e-5 and 1e-4 respectively, the command would look like:

```bash
bash finetuning/srun/srun_ln_vt_lora_llm_grouped.sh youcook2 1 1e-4 1e-5 finetuning_example Efficient-Large-Model/NVILA-Lite-8B lite auto 16
```

#### Note:

Before launching the above command, the paths to the youcook2 dataset media directory and LLaVa-formatted json captions must be listed under "youcook2" in a registry file such as `llava/data/registry/datasets/default.yaml` as described above


## Evaluation with LoRA


If evaluating a checkpoint finetuned with LoRA, the evaluation launch command should specify paths to both the model base and the LoRA checkpoint while also including the "--lora_enable" flag as shown below

```bash
CHECKPOINT_PATH="<path-to-lora-checkpoint>"
MODEL_NAME=NVILA-15B
MODEL_ID=Efficient-Large-Model/$MODEL_NAME
huggingface-cli download $MODEL_ID

vila-eval \
    --lora-path $CHECKPOINT_PATH \
    --model-path $MODEL_ID \
    --model-name $MODEL_NAME \
    --lora_enable \
    --conv-mode auto \
    --tags-include local
```

## Inference with LoRA

When running inference on a checkpoint finetuned with LoRA, the inference launch command should also specify paths to both the model base and the LoRA checkpoint as shown below

```bash
# image description
vila-infer \
    --model-path <path-to-lora-checkpoints> \
    --model-base Efficient-Large-Model/NVILA-15B \
    --conv-mode auto \
    --text "Please describe the image" \
    --media inference_test/test_data/caption_meat.jpeg

# video description
vila-infer \
    --lora-path <path-to-lora-checkpoints> \
    --model-path Efficient-Large-Model/NVILA-15B \
    --conv-mode auto \
    --text "Please describe the video" \
    --media https://huggingface.co/datasets/Efficient-Large-Model/VILA-inference-demos/resolve/main/OAI-sora-tokyo-walk.mp4

```

## Main findings

When fine-tuning the vision encoder (ViT) and language model (LLM) together using PEFT methods, we observe that the learning rate should be set differently for VE and LLM: the learning rate for the ViT part will be 5-50x smaller than that for the LLM part.
On the other hand, we also observe that fine-tuning the vision encoder with Layernorm can achieve comparable performance as LoRA while being more computational-efficient: it can reduce the training time by 25% compared to applying LoRA for the vision encoder. With the curated configuration setup, NVILA can be quickly finetuned to various downstream tasks under 24 GB memory with on-par performance.

## Results on various downstream tasks

![image](./results-qwen2-full.png)

## NVILA 8B - Lite Performance Table: Youcook2 Dataset Finetuning under different PEFT strategies and learning rates for vision encoder / LLM

![image](./peft_lr_ablations.png)

That's it. Enjoy VILA!
