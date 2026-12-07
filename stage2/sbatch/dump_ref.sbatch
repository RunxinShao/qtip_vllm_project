#!/bin/bash
# Ground truth from the official QTIP code (layer 0 of the 2/3/4-bit models).
#   sbatch stage2/sbatch/dump_ref.sbatch
#SBATCH --job-name=qtip-ref
#SBATCH --partition=gpu,gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -euo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_QTIP"
mkdir -p $WORK/stage2
for b in 2 3 4; do
  eval M=\$M_QTIP$b
  PYTHONPATH=$QTIP_REPO python stage2/dump_official_layer.py --model $M --out $WORK/stage2/ref_${b}bit.pt
done
