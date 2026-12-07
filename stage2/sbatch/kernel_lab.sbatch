#!/bin/bash
# Official CUDA kernel vs Triton variants, batch 1, same GPU.
#   sbatch stage2/sbatch/kernel_lab.sbatch
#SBATCH --job-name=kernel-lab
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_QTIP"
[ -n "${SKIP_OFFICIAL:-}" ] || PYTHONPATH=$QTIP_REPO python stage2/bench_official_kernel.py 2>&1 | grep -v Warning
activate_env "$ENV_VLLM"
PYTHONPATH=$WORK/vllm-dev python stage2/kernel_lab.py
