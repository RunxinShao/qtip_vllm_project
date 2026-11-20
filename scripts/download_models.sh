#!/bin/bash
# 下载全部模型到 /scratch。需要 huggingface_hub（环境 A 里已经装了）。
# 所有仓库都是非 gated 的，不需要 HF token。
set -euo pipefail
source "$(dirname "$0")/../env/common.sh"
activate_env "$ENV_VLLM"
export HF_HUB_ENABLE_HF_TRANSFER=1     # 多线程下载，快很多

dl() {  # dl <repo> <本地目录> [额外参数]
  local repo=$1 dir=$2; shift 2
  echo ">>> $repo -> $dir"
  hf download "$repo" --local-dir "$dir" "$@"
}

# 基座：unsloth 的非 gated 镜像。4 个 safetensors 分片的字节数与 meta-llama 官方逐一相同（见文档第 3 章）。
dl unsloth/Meta-Llama-3.1-8B-Instruct            "$M_BF16"
# QTIP 官方预量化（HYB code, L=16, V=2, K=2/3/4）
dl relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit       "$M_QTIP2"
dl relaxml/Llama-3.1-8b-Instruct-QTIP-3Bit       "$M_QTIP3"
dl relaxml/Llama-3.1-8b-Instruct-QTIP-4Bit       "$M_QTIP4"
# 社区现成的 4-bit 标量量化（中期汇报用；第 2 阶段换成自己量化的版本）
dl hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4  "$M_AWQ4"
dl hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4 "$M_GPTQ4"

du -sh "$MODELS"/*
