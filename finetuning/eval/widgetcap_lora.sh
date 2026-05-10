
#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
MODEL_BASE=Efficient-Large-Model/Llama-3-VILA1.5-8B-fix
echo $MODEL_PATH
if [ "$#" -ge 2 ]; then
    MODEL_BASE="$2"
fi

CONV_MODE=llama_3
if [ "$#" -ge 3 ]; then
    CONV_MODE="$3"
fi

RANK=0              # Rank of the job (multi-node)
YOUR_ANSWER_PATH=/lustre/fsw/portfolios/nvr/users/${USER}/eval_output/${MODEL_NAME}/widgetcap/

mkdir -p ${YOUR_ANSWER_PATH}

GENERATION_CONFIG='{"max_new_tokens": 128, "temperature": 0, "top_p": 0.2}'
torchrun --nproc-per-node=8 \
    llava/eval/widgetcap.py \
    --model-base $MODEL_BASE \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --answers-file ${YOUR_ANSWER_PATH}/results.jsonl
