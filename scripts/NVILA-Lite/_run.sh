#/bin/bash
set -e

# Qwen2-VL-7B-Instruct
BASEDIR=runs/train

mkdir -p $BASEDIR
rm -f core.*

# Handle interrupt signal and cleanup all slurm (training) jobs
exitfn () {
    trap SIGINT  # Restore signal handling for SIGINT.
    for stage in align pretrain sft; do
        full_jname=$VILA_SLURM_ACCOUNT:train/$MODEL-$stage
        echo 'Aarghh Interuption! Canceling jobs' $full_jname
        scancel -n $full_jname
    done
    exit -1
}
trap "exitfn" INT

# export VILA_DATASETS=nvidia,draco-oci-iad,eagle@draco

DATASET=${1:-gemini_thinking_data}
# DATASET=${1:-thinking/tabmwp+thinking/chartqa_train_18k}
# DATASET=sharegpt4v_sft+vflan
CKPT_PATH=${2:-Efficient-Large-Model/NVILA-Lite-2B}
# MODEL=${MODEL:-"qwen2-vl-7b-instruct"}
MODEL=$(basename $CKPT_PATH)
DATASET_NAME=$(echo $DATASET | sed 's/\//--/g')
echo $DATASET_NAME

JNAME=${3:-"$MODEL-sft-$DATASET_NAME"}
NNODES=8

if [ ! -f $BASEDIR/$JNAME/model/config.json ]; then
    vila-run \
        --mode train \
        --job-name $JNAME \
        --nodes $NNODES \
        --output-dir $BASEDIR/$JNAME \
        bash scripts/NVILA-Lite/sft.sh \
            $CKPT_PATH \
            $DATASET
        # Efficient-Large-Model/NVILA-Lite-8B \
        # $DATASET
fi

# if [ ! -f $BASEDIR/$MODEL-pretrain/model/config.json ]; then
#     vila-run \
#         --mode train \
#         --job-name $MODEL-pretrain \
#         --nodes 16 \
#         --output-dir $BASEDIR/$MODEL-pretrain \
#         scripts/v2_0/$MODEL/2_pretrain.sh \
#             $BASEDIR/$MODEL-align/model
# fi

echo "Evaluating $MODEL-sft-$DATASET"
vila-eval \
    --model-name $MODEL-sft-$DATASET \
    --model-path $BASEDIR/$MODEL-sft-$DATASET/model \
    --conv-mode auto \
    --tags-include local \
    --tags-exclude video
