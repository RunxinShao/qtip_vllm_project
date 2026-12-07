#!/bin/bash
# Level 2 inside vLLM (layer 0 vs official dumps) + a short generation.
#   sbatch stage2/sbatch/debug_layer.sbatch
#SBATCH --job-name=qtip-debug
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
export PYTHONPATH=$WORK/vllm-dev VLLM_ALLOW_INSECURE_SERIALIZATION=1
nvidia-smi --query-gpu=name --format=csv,noheader
for eager in --enforce-eager ""; do
  echo "=== eager flag: '$eager'"
  python stage2/debug_vllm_layer.py --model $M_QTIP2 --ref $WORK/stage2/ref_2bit.pt $eager 2>&1 \
    | grep -E "rel_err|batch|Error|error|Traceback" | grep -v "Attempted to load"
done
