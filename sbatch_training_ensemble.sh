#!/usr/bin/env bash

#SBATCH --job-name=cil_simple
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --nodelist=piora1,piora2

# Stop the script if a command fails or if an undefined variable is used
set -eo pipefail

# Define environment variables for torchrun
export HF_TOKEN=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
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16

srun apptainer exec \
        --nv --fakeroot \
        --no-mount home \
        --bind /scratch/zyi/ETH/CIL:/scratch \
        --bind /scratch/zyi/.cache:/root/.cache \
        --bind /scratch/zyi/.config:/root/.config \
        --bind /scratch/zyi/.triton:/root/.triton \
        --env HF_TOKEN=$HF_TOKEN \
        --pwd /scratch /scratch/zyi/Containers/CIL/pytorch_25.06-py3 \
    python phase2_ensemble_multi_gpu.py