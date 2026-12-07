#!/bin/bash
# Levels 1-2 for the plain-PyTorch reference against the official dumps.
#   sbatch stage2/sbatch/check_ref.sbatch
#SBATCH --job-name=qtip-check
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
nvidia-smi --query-gpu=name --format=csv,noheader
for b in 2 3 4; do
  eval M=\$M_QTIP$b
  echo "=== ${b}-bit"
  python stage2/check_reference.py --model $M --ref $WORK/stage2/ref_${b}bit.pt
done
