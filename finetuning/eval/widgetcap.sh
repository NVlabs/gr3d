
#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH

CONV_MODE=llama_3   # Convolution mode
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi
RANK=0              # Rank of the job (multi-node)

YOUR_ANSWER_PATH=/lustre/fsw/portfolios/nvr/users/${USER}/eval_output/${MODEL_NAME}/widgetcap/
mkdir -p ${YOUR_ANSWER_PATH}

GENERATION_CONFIG='{"max_new_tokens": 128, "temperature": 0, "top_p": 0.2}'
torchrun --nproc-per-node=8 \
    llava/eval/widgetcap.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG"
