#!/usr/bin/env bash

#SBATCH --job-name=reasoning_exps
#SBATCH --array=0-47%8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --output=slurm-%A_%a-reexp.out
#SBATCH --error=slurm-%A_%a-reexp.err
#SBATCH --nodelist=sbrinz

set -eo pipefail

export OMP_NUM_THREADS=16
export HF_TOKEN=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

ml slurm

# Array indexes: 0-31
# We have 3 models x 2 data types x 8 runs = 48 jobs.
#
# model_id (0-2):
# 0 -> siebert/sentiment-roberta-large-english
# 1 -> LiYuan/amazon-review-sentiment-analysis
# 2 -> deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
#
# data_id (0-1):
# 0 -> original
# 1 -> reasoning
#
# run_id (0-7):
# 0 to 7

idx=$SLURM_ARRAY_TASK_ID

run_id=$((idx % 8))
idx=$((idx / 8))

data_id=$((idx % 2))
model_id=$((idx / 2))

if [ $model_id -eq 0 ]; then
    MODEL="siebert/sentiment-roberta-large-english"
    BS=16
    LR=2e-5
elif [ $model_id -eq 1 ]; then
    MODEL="LiYuan/amazon-review-sentiment-analysis"
    BS=16
    LR=2e-5
else
    MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    BS=16
    LR=2e-5
fi

if [ $data_id -eq 0 ]; then
    DATA_TYPE="original"
else
    DATA_TYPE="reasoning"
fi

echo "Running Model: $MODEL | Data Type: $DATA_TYPE | Run ID: $run_id"

apptainer exec \
    --nv --fakeroot \
    --no-mount home \
    --bind /scratch/zyi/ETHz/CIL:/scratch \
    --bind /scratch/zyi/.cache:/root/.cache \
    --bind /scratch/zyi/.config:/root/.config \
    --env HF_TOKEN=$HF_TOKEN \
    --pwd /scratch /scratch/zyi/Containers/CIL/pytorch_26.03-py3 \
bash -c "python -u experiment_reasoning.py --model_name_or_path \"$MODEL\" --data_type \"$DATA_TYPE\" --run_index \"$run_id\" --batch_size $BS --lr $LR --epochs 2"
