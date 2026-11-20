#!/bin/bash
# vLLM 并发扫描：BF16 与 4-bit（社区 AWQ / GPTQ）。所有配置在同一张卡、同一 vLLM 版本、同一负载下测。
#   sbatch stage1/sbatch/sweep.sbatch
#   sbatch --export=ALL,CONFIGS="awq4" stage1/sbatch/sweep.sbatch
#SBATCH --job-name=sweep
# 两个分区都可以排；时限 <2h 更容易被 SLURM backfill 提前调度
#SBATCH --partition=gpu,gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv | tee stage1/results/logs/gpu_${SLURM_JOB_ID}.csv
python -c "import vllm;print('vllm', vllm.__version__)"

declare -A PATHS=([bf16]=$M_BF16 [awq4]=$M_AWQ4 [gptq4]=$M_GPTQ4)
# gptq4 社区模型是 desc_act=True，vLLM 0.32 已不支持；第 2 阶段自己量化
for cfg in ${CONFIGS:-bf16 awq4}; do
  bash stage1/sweep_serving.sh $cfg "${PATHS[$cfg]}"
done
