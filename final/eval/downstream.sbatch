#!/bin/bash
# Q3: downstream accuracy (ARC-Challenge, GSM8K 5-shot) of BF16, AWQ 4-bit and QTIP 2/3/4-bit,
# all inside the same vLLM build (our qtip branch), one GPU, one job.
#   sbatch final/eval/downstream.sbatch
#   sbatch --export=ALL,CONFIGS="qtip2 awq4",LIMIT=50 final/eval/downstream.sbatch   # quick check
# Needs: the environment of env/common.sh ($ENV_VLLM with vLLM 0.32 + datasets) and the models in
# $MODELS (already downloaded for stages 1-2). Datasets are fetched from the HuggingFace hub on
# first use into $HF_HOME (allenai/ai2_arc, openai/gsm8k; a few MB).
# Estimated time on an A100: about 5-10 min per configuration (QTIP slower than BF16).
#SBATCH --job-name=downstream
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_VLLM"
export PYTHONPATH=$WORK/vllm-dev          # our vLLM branch (QTIP support)
mkdir -p final/eval/results final/eval/logs
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee final/eval/logs/gpu_${SLURM_JOB_ID:-local}.csv
declare -A PATHS=([bf16]=$M_BF16 [awq4]=$M_AWQ4 [gptq4]=$M_GPTQ4 [qtip2]=$M_QTIP2 [qtip3]=$M_QTIP3 [qtip4]=$M_QTIP4)
for cfg in ${CONFIGS:-bf16 awq4 qtip4 qtip3 qtip2}; do
  python final/eval/downstream.py --model "${PATHS[$cfg]}" --name $cfg ${LIMIT:+--limit $LIMIT} \
    2>&1 | tee final/eval/logs/downstream_${cfg}.log
done
python final/eval/summarize.py | tee final/eval/results/summary.md
