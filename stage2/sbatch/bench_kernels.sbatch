#!/bin/bash
# Kernel microbenchmark (stage2/bench_kernels.py).
#   sbatch stage2/sbatch/bench_kernels.sbatch
#   sbatch --gres=gpu:l40s:1 --export=ALL,TAG=l40s stage2/sbatch/bench_kernels.sbatch
#SBATCH --job-name=qtip-bench
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
export PYTHONPATH=$WORK/vllm-dev
mkdir -p stage2/results
python stage2/bench_kernels.py --out stage2/results/kernels_${TAG:-a100}.json
