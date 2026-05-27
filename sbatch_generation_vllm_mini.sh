#!/usr/bin/env bash

#SBATCH --job-name=cil_vllm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --output=slurm-%j-phase1-mini.out
#SBATCH --error=slurm-%j-phase1-mini.err

set -eo pipefail

export OMP_NUM_THREADS=16
export HF_TOKEN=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
export PYTHONUNBUFFERED=1

# Make sure InfiniBand is preferred (as instructed: connected over InfiniBand, no Ethernet)
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0

ml slurm

echo "=== PHASE 1: vLLM Generation ==="
# Launch vLLM Generation (1 task per node, each uses its 4 GPUs via Tensor Parallelism)
CMD_PHASE1="apptainer exec \\
        --nv --fakeroot \\
        --no-mount home \\
        --bind /scratch/zyi/ETHz/CIL:/scratch \\
        --bind /scratch/zyi/.cache:/root/.cache \\
        --bind /scratch/zyi/.config:/root/.config \\
        --bind /scratch/zyi/.triton:/root/.triton \\
        --env HF_TOKEN=\$HF_TOKEN \\
        --env SLURM_NODEID=\$SLURM_NODEID \\
        --env SLURM_NNODES=\$SLURM_NNODES \\
        --env TRITON_CACHE_DIR=/root/.triton/cache \\
        --env VLLM_NO_USAGE_STATS=1 \\
        --env PYTHONPATH=/usr/local/lib/python3.12/dist-packages/vllm/third_party:\$PYTHONPATH \\
        --env TRITON_LIBCUDA_PATH=\"/root/.triton/cuda_compat\" \\
        --pwd /scratch /scratch/zyi/Containers/CIL/pytorch_26.03-py3 \\
    bash -c 'mkdir -p /root/.triton/cuda_compat && ln -sf /.singularity.d/libs/libcuda.so /root/.triton/cuda_compat/libcuda.so.1 && ln -sf /.singularity.d/libs/libcuda.so /root/.triton/cuda_compat/libcuda.so && unset MASTER_ADDR MASTER_PORT WORLD_SIZE RANK LOCAL_RANK; python experiment_assisted_reasoning.py --input_dir reasoning_v3 --output_dir reasoning_v3_mini_assisted'"
    # bash -c 'mkdir -p /root/.triton/cuda_compat && ln -sf /.singularity.d/libs/libcuda.so /root/.triton/cuda_compat/libcuda.so.1 && ln -sf /.singularity.d/libs/libcuda.so /root/.triton/cuda_compat/libcuda.so && unset MASTER_ADDR MASTER_PORT WORLD_SIZE RANK LOCAL_RANK; python phase1_generation_vllm_mini.py'"

srun --nodes=$SLURM_NNODES --ntasks-per-node=8 --gpus-per-task=1 --cpu-bind=mask_cpu:0xFFFF,0xFFFF0000,0xFFFF00000000,0xFFFF000000000000,0xFFFF0000000000000000,0xFFFF00000000000000000000,0xFFFF000000000000000000000000,0xFFFF0000000000000000000000000000 bash -c "$CMD_PHASE1"

echo "=== Phase 1 Completed ==="
