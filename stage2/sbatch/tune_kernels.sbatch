#!/bin/bash
# Launch-config sweep of the integrated kernels (stage2/tune_kernels.py).
#   sbatch stage2/sbatch/tune_kernels.sbatch
#SBATCH --job-name=qtip-tune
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
PYTHONPATH=$WORK/vllm-dev python stage2/${SCRIPT:-tune_kernels.py}
