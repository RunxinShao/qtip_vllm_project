#!/bin/bash
# Serving sweep of BF16, AWQ-4bit and QTIP 2/3/4-bit on ONE GPU in ONE job, so all
# numbers are comparable (stage-1 baselines ran on a different A100 variant).
# Same workload as stage 1 (stage1/sweep_serving.sh): input 128, output 512.
#   sbatch stage2/sbatch/sweep_all.sbatch
#   sbatch --gres=gpu:l40s:1 --export=ALL,TAG=l40s,CONCURRENCIES=1 stage2/sbatch/sweep_all.sbatch
#SBATCH --job-name=sweep-all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=07:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
export PYTHONPATH=$WORK/vllm-dev
export RESULTS=$PROJ/stage2/results/${TAG:-a100}
mkdir -p "$RESULTS/logs"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$RESULTS/logs/gpu_${SLURM_JOB_ID}.csv"
declare -A PATHS=([bf16]=$M_BF16 [awq4]=$M_AWQ4 [qtip2]=$M_QTIP2 [qtip3]=$M_QTIP3 [qtip4]=$M_QTIP4)
for cfg in ${CONFIGS:-bf16 awq4 qtip2 qtip3 qtip4}; do
  bash stage1/sweep_serving.sh $cfg "${PATHS[$cfg]}"
done
