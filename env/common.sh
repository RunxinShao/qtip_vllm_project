# 所有脚本共用的路径配置。用法：source env/common.sh
# 原则：代码放 $HOME（不清理、小），大文件（权重、缓存）放 /scratch（大、但每学期清理）。

export PROJ=${PROJ:-$HOME/qtip_vllm_project}        # 本项目代码（从笔记本 rsync 过来）
export WORK=/scratch/$USER/qtip_vllm                 # 大文件根目录
export HF_HOME=$WORK/hf_cache                        # HuggingFace 缓存（数据集、hub）
export MODELS=$WORK/models                           # 下载好的模型权重，每个模型一个目录
export QTIP_REPO=$WORK/qtip                          # QTIP 官方仓库
export PIP_CACHE_DIR=$WORK/pip_cache
export UV_CACHE_DIR=$WORK/uv_cache
export TMPDIR=${TMPDIR:-$WORK/tmp}
export TRITON_CACHE_DIR=$WORK/triton_cache
export VLLM_CACHE_ROOT=$WORK/vllm_cache
# 忽略 ~/.local/lib/pythonX.Y/site-packages（pip install --user 装的包）。
# 实测踩坑：那里有一个旧的 numpy 1.26.4，优先级高于 conda 环境，导致 pandas 3 import 失败。
export PYTHONNOUSERSITE=1
# Explorer 全局设置了 http_proxy/https_proxy（10.99.0.130:3128），却没有 no_proxy。
# 不加这一行，curl 和 vllm bench 访问 127.0.0.1 上的 vLLM server 也会走代理，永远连不上（实测踩坑）。
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1
mkdir -p "$HF_HOME" "$MODELS" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"

# 两套互相独立的 conda 环境（不要混用：两者要求的 torch / CUDA 版本不同）
export ENV_VLLM=${ENV_VLLM:-$HOME/envs/vllm-0.32-cu129}      # 环境 A：vLLM 0.32.0+cu129（速度实验 + vLLM 内的 perplexity）
export ENV_QTIP=$HOME/envs/qtip      # 环境 B：QTIP 官方仓库（torch 2.4 + 自编译 CUDA kernel）

# 统一的模型路径（prepare_models.py 处理过 tokenizer 之后的目录）
export M_BF16=$MODELS/Llama-3.1-8B-Instruct
export M_AWQ4=$MODELS/Llama-3.1-8B-Instruct-AWQ-INT4
export M_GPTQ4=$MODELS/Llama-3.1-8B-Instruct-GPTQ-INT4
export M_QTIP2=$MODELS/Llama-3.1-8b-Instruct-QTIP-2Bit
export M_QTIP3=$MODELS/Llama-3.1-8b-Instruct-QTIP-3Bit
export M_QTIP4=$MODELS/Llama-3.1-8b-Instruct-QTIP-4Bit
export TOKENIZER_DIR=$MODELS/llama31-official-tokenizer

# flashinfer 的采样 kernel 要在第一次用到时现场编译（JIT）：GPU 节点自带的 nvcc 太旧（不认识
# --compress-mode），换成 CUDA 12.8 模块编出来的又超出节点驱动支持的版本（实测都失败）。
# 第 2 阶段起改用 vLLM 的 PyTorch 采样器；所有配置同一设置，对比仍然公平。
export VLLM_USE_FLASHINFER_SAMPLER=0

activate_env() {   # 用法：activate_env $ENV_VLLM
  module load anaconda3/2024.06
  eval "$(conda shell.bash hook)"
  conda activate "$1"
}
