#!/bin/bash

set -e

TASK=$1
MODEL_PATH=$2
CONV_MODE=$3

REAL_TASK=$TASK

NUM_VIDEO_FRAMES=$(echo "$TASK" | cut -d'-' -f2-)
IFS='-' read -ra segments <<< "$TASK"
unset segments[${#segments[@]}-1]
TASK=$(IFS=-; echo "${segments[*]}")

MAX_TILES=$4

# Check if MODEL_PATH ends with "/model" and remove it if it does
MODEL_NAME=$(basename $MODEL_PATH)

if [[ "$MODEL_PATH" == */model ]]; then
    SHORT_MODEL_PATH=${MODEL_PATH%/model}
    echo "Removed trailing '/model' from MODEL_PATH: $MODEL_PATH -> $SHORT_MODEL_PATH"
	MODEL_NAME=$(basename $SHORT_MODEL_PATH)
fi

echo TASK: $TASK, REAL_TASK: $REAL_TASK
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/lmms-$REAL_TASK"}
echo OUTPUT_DIR: $OUTPUT_DIR


NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}

export LMMS_EVAL_PLUGINS=llava.eval.lmms
export HF_HOME=$HOME/.cache/huggingface
export CACHE_DIR=$OUTPUT_DIR/cache

# Set model_args conditionally based on whether NEW_ARG is provided or not
MODEL_ARGS="model_path=$MODEL_PATH,conv_mode=$CONV_MODE,num_video_frames=$NUM_VIDEO_FRAMES,max_tiles=$MAX_TILES"

torchrun --nproc_per_node=$NPROC_PER_NODE \
	-m lmms_eval \
	--model vila_internal \
	--model_args $MODEL_ARGS \
	--tasks $TASK \
	--log_samples \
	--output_path $OUTPUT_DIR

echo $OUTPUT_DIR
# mv $OUTPUT_DIR/*/*_results.json $OUTPUT_DIR/results.json || true
# mv $OUTPUT_DIR/*/*_samples_*.jsonl $OUTPUT_DIR/samples.jsonl || true

# Copy JSON/JSONL
find $OUTPUT_DIR -path "$OUTPUT_DIR/*/*.json" -exec cp -v {} $OUTPUT_DIR \; || true
find $OUTPUT_DIR -path "$OUTPUT_DIR/*/*.jsonl" -exec cp -v {} $OUTPUT_DIR \; || true

# Clean up cache to avoid too many files error on NFS
rm -rfv $OUTPUT_DIR/cache
