#!/usr/bin/env bash

#SBATCH --job-name=cil_ds_ensemble16
#SBATCH --array=0-15%8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --output=slurm-%A_%a-ensemble16.out
#SBATCH --error=slurm-%A_%a-ensemble16.err
#SBATCH --nodelist=sbrinz

set -eo pipefail

export OMP_NUM_THREADS=16
export HF_TOKEN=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

ml slurm

echo "=== PHASE 2: Training 16 copies - Job \$SLURM_ARRAY_TASK_ID ==="

# Using apptainer like in the ddp script
apptainer exec \
    --nv --fakeroot \
    --no-mount home \
    --bind /scratch/zyi/ETHz/CIL:/scratch \
    --bind /scratch/zyi/.cache:/root/.cache \
    --bind /scratch/zyi/.config:/root/.config \
    --env HF_TOKEN=$HF_TOKEN \
    --pwd /scratch /scratch/zyi/Containers/CIL/pytorch_26.03-py3 \
bash -c "python phase2_baseline_single_gpu_reasoning_ensemble16.py --mode train --index \$SLURM_ARRAY_TASK_ID"

# apptainer exec ... bash -c "python phase2_baseline_single_gpu_reasoning_ensemble16.py --mode aggregate"
