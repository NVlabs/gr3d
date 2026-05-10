#!/bin/bash
CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=auto
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/cococls"}
GENERATION_CONFIG='{"max_new_tokens": 32, "temperature": 0}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/model_region_cls.py \
    --model-path $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-folder $OUTPUT_DIR/answers

output_file=$OUTPUT_DIR/answers/merge.jsonl


# Clear out the output file if it exists.
> "$output_file"

# Loop through the indices and concatenate each file.
for IDX in $(seq 0 $((NPROC_PER_NODE-1))); do
    cat $OUTPUT_DIR/answers/${IDX}.jsonl >> "$output_file"
done

python scripts/srgpt/eval/eval_coco_obo.py $output_file