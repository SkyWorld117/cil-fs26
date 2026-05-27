#!/usr/bin/env bash

#SBATCH --job-name=cil_simple
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1

# Stop the script if a command fails or if an undefined variable is used
set -eo pipefail

# Define environment variables for torchrun
export HF_TOKEN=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
export PYTHONUNBUFFERED=1

srun apptainer exec \
        --nv --fakeroot \
        --no-mount home \
        --bind /home/zyi/ML/CIL:/scratch \
        --bind /scratch/zyi/.cache:/root/.cache \
        --bind /home/zyi/.config:/root/.config \
        --bind /home/zyi/.triton:/root/.triton \
        --env HF_TOKEN=$HF_TOKEN \
        --pwd /scratch /home/zyi/ML/pytorch_26.03-py3 \
    python phase2_ensemble_single_gpu.py
    # python phase2_baseline_single_gpu_corn.py
    # python phase2_baseline_single_gpu.py