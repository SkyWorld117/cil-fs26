#!/usr/bin/env bash

#SBATCH --job-name=baseline_exps
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --output=slurm-%j-baseline.out
#SBATCH --error=slurm-%j-baseline.err
#SBATCH --nodelist=sbrinz

set -eo pipefail

export OMP_NUM_THREADS=16
export HF_TOKEN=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

ml slurm

apptainer exec \
    --nv --fakeroot \
    --no-mount home \
    --bind /scratch/zyi/ETHz/CIL:/scratch \
    --bind /scratch/zyi/.cache:/root/.cache \
    --bind /scratch/zyi/.config:/root/.config \
    --env HF_TOKEN=$HF_TOKEN \
    --pwd /scratch /scratch/zyi/Containers/CIL/pytorch_26.03-py3 \
bash -c "python -u experiment_baseline.py --batch_size 64 --device cuda"
