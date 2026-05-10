#!/bin/bash

JOB_SCRIPT=$1

# Extract RUN_NAME from the job script
RUN_NAME=$(grep -oP '(?<=^DEFAULT_RUN_NAME=")[^"]*' "$JOB_SCRIPT")

# Set timestamp and job script name
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
JOB_SCRIPT_NAME=$(basename "$JOB_SCRIPT" .sh)

# Construct logs directory name
if [ -n "$RUN_NAME" ]; then
    LOGS_DIR="/lustre/fsw/portfolios/nvr/users/anchiehc/logs/${TIMESTAMP}_${RUN_NAME}"
else
    LOGS_DIR="/lustre/fsw/portfolios/nvr/users/anchiehc/logs/${TIMESTAMP}_${JOB_SCRIPT_NAME}"
fi

echo "Logs directory: $LOGS_DIR"

PARTITION="grizzly,polar,polar3,polar4"
TIME="4"
TIME_MIN="4"
GPUS=8
NNODES=$2

if [ -n "$4" ]; then
  echo "ACCOUNT is set by argument: $4"
  ACCOUNT=$4
else
  echo "ACCOUNT is not set by argument. Using default: nvr_lpr_nvgptvision"
  ACCOUNT="nvr_lpr_nvgptvision"
fi

if [ ! -d "$LOGS_DIR" ]; then
    mkdir -p "$LOGS_DIR"
fi

submit_mnjob() {
    output=$(submit_job --account $ACCOUNT --nodes $NNODES --duration $TIME --duration_min $TIME_MIN \
    --logroot $LOGS_DIR \
    --partition $PARTITION \
    --gpu $GPUS \
    -c 248 \
    --coolname \
    --baremetal \
    --workdir /lustre/fsw/portfolios/nvr/users/anchiehc/project/SpatialAgents/RVILA \
    --command "bash $JOB_SCRIPT" 2>&1) # stdout and stderr
    echo "$output" | grep "Submitted batch job" | awk '{print $4}'
}

# Set the maximum number of trials
MAX_TRIALS=$3
TRIAL_COUNT=0
LAST_STATUS=""

# Loop to continuously submit the job
while [ $TRIAL_COUNT -lt $MAX_TRIALS ]; do
    TRIAL_COUNT=$((TRIAL_COUNT + 1))
    JOB_ID=$(submit_mnjob)

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Submitted job $JOB_ID (Trial $TRIAL_COUNT/$MAX_TRIALS) using script: $JOB_SCRIPT"

    sleep 30

    while squeue | grep -q "$JOB_ID"; do
        CURRENT_STATUS=$(squeue | grep "$JOB_ID" | awk '{print $5}')  # Get job status (e.g., R for running, PD for pending)

        if [ "$CURRENT_STATUS" != "$LAST_STATUS" ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Job $JOB_ID status: $CURRENT_STATUS"
            LAST_STATUS="$CURRENT_STATUS"
        fi

        sleep 180
    done

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Job $JOB_ID has finished executing."

    if [ $TRIAL_COUNT -lt $MAX_TRIALS ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Resubmitting the job..."
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Reached maximum number of trials ($MAX_TRIALS). Exiting."
    fi
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Script completed."
