#!/usr/bin/env bash

#SBATCH --job-name=cil_ds_single_node
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --output=slurm-%j-reasoning-ddp-single.out

set -eo pipefail

export OMP_NUM_THREADS=24
export HF_TOKEN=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

ml slurm

echo "=== PHASE 2: DDP Reasoning Training on Single Node (4 GPUs) ==="

CMD_PHASE2="apptainer exec \\
        --nv --fakeroot \\
        --no-mount home \\
        --bind /home/zyi/ML/CIL:/scratch \\
        --bind /home/zyi/.cache:/root/.cache \\
        --bind /home/zyi/.config:/root/.config \\
        --env HF_TOKEN=\$HF_TOKEN \\
        --pwd /scratch /home/zyi/ML/pytorch_26.03-py3 \\
    bash -c 'torchrun \\
        --nnodes=1 \\
        --nproc_per_node=4 \\
    phase2_ddp_single_node_reasoning.py'"

srun --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 bash -c "$CMD_PHASE2"