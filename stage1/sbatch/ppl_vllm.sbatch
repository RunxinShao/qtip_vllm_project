#!/bin/bash
# 在 vLLM 里测 BF16 / AWQ-INT4 / GPTQ-INT4 的 perplexity（与官方脚本同一份 token、同一 ctx）。
# BF16 这一项同时是"管线一致性检查"：它必须与 QTIP 官方脚本测出的 BF16 数字几乎相同。
#SBATCH --job-name=ppl-vllm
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
SEQLEN=${SEQLEN:-8192}
mkdir -p stage1/results/logs

[ -f $WORK/ppl_tokens/vllm_env/meta_${SEQLEN}.json ] || \
  python stage1/dump_ppl_tokens.py --out $WORK/ppl_tokens/vllm_env --seqlen $SEQLEN

declare -A PATHS=([bf16]=$M_BF16 [awq4]=$M_AWQ4 [gptq4]=$M_GPTQ4)
# gptq4 社区模型是 desc_act=True，vLLM 0.32 已不支持；第 2 阶段自己量化
for cfg in ${CONFIGS:-bf16 awq4}; do
  [ -f stage1/results/ppl/vllm_${cfg}_ctx${SEQLEN}.json ] && { echo "skip $cfg"; continue; }
  python stage1/ppl_vllm.py --model "${PATHS[$cfg]}" --name $cfg --tokens $WORK/ppl_tokens/vllm_env \
    --seqlen $SEQLEN 2>&1 | tee stage1/results/logs/ppl_vllm_${cfg}_ctx${SEQLEN}.log
done
