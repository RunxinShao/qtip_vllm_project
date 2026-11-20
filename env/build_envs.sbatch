#!/bin/bash
# 在 CPU 节点上构建环境（编译 CUDA 扩展只需要 nvcc，不需要真的 GPU）。
#   sbatch --export=ALL,WHICH=vllm env/build_envs.sbatch
#   sbatch --export=ALL,WHICH=qtip env/build_envs.sbatch
#SBATCH --job-name=build-env
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -euo pipefail
cd "$HOME/qtip_vllm_project"
case "${WHICH:?set WHICH=vllm|qtip}" in
  vllm) bash env/setup_vllm_env.sh ;;
  qtip) bash env/setup_qtip_env.sh ;;
esac
