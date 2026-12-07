#!/bin/bash
# Level 4: perplexity of the published QTIP checkpoints inside vLLM (our branch),
# same token windows as the official eval_ppl.py. Target: |vLLM - official| < 0.02.
#   sbatch stage2/sbatch/ppl_qtip_vllm.sbatch
#   sbatch --export=ALL,CONFIGS=qtip2 stage2/sbatch/ppl_qtip_vllm.sbatch
#SBATCH --job-name=ppl-qtip-vllm
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
export PYTHONPATH=$WORK/vllm-dev
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p stage2/results/ppl stage2/results/logs
declare -A PATHS=([qtip2]=$M_QTIP2 [qtip3]=$M_QTIP3 [qtip4]=$M_QTIP4)
for cfg in ${CONFIGS:-qtip2 qtip3 qtip4}; do
  python stage1/ppl_vllm.py --model "${PATHS[$cfg]}" --name $cfg --tokens $WORK/ppl_tokens/vllm_env \
    --out stage2/results/ppl ${PPL_ARGS:-} 2>&1 | tee stage2/results/logs/ppl_vllm_${cfg}.log
done
