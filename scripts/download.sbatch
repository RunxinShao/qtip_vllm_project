#!/bin/bash
# 下载 + 准备模型（纯网络/IO，用 CPU 节点）。依赖环境 A 先装好。
#SBATCH --job-name=download
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -euo pipefail
cd "$HOME/qtip_vllm_project"
bash scripts/download_models.sh
source env/common.sh && activate_env "$ENV_VLLM"
python scripts/prepare_models.py
