#!/bin/bash
# 环境 A：vLLM。在计算节点上跑（sbatch env/build_envs.sbatch），不要在 login 节点装。
set -euo pipefail
source "$(dirname "$0")/common.sh"

module load anaconda3/2024.06
eval "$(conda shell.bash hook)"

if [ ! -x "$ENV_VLLM/bin/python" ]; then
  conda create -y -p "$ENV_VLLM" python=3.12
fi
conda activate "$ENV_VLLM"

pip install -U pip uv
# vLLM 的 wheel 自带匹配的 torch 和 CUDA runtime，不需要 module load cuda。
# 但是！PyPI 上最新的 vLLM（0.33.0）只有 CUDA 13 构建，而 Explorer 的 H200 节点驱动是 570.86（最高 CUDA 12.8），
# 跑不了 CUDA 13。所以锁定 vLLM 0.32.0 的 cu129 构建（CUDA 12.x 的 minor-version 兼容让 12.9 runtime 能在 12.8 驱动上跑），
# torch 也从 PyTorch 的 cu129 索引安装。
VLLM_VERSION=${VLLM_VERSION:-0.32.0}
VLLM_CUDA=${VLLM_CUDA:-cu129}
uv pip install "vllm==${VLLM_VERSION}+${VLLM_CUDA}" \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${VLLM_CUDA}" \
  --extra-index-url "https://download.pytorch.org/whl/${VLLM_CUDA}" \
  --index-strategy unsafe-best-match
# 坑：unsafe-best-match 会从 PyPI 挑最新的 torchcodec 0.17.0（CUDA 13 构建、配 torch 2.14），
# 而 `import vllm` 会经由 vllm.multimodal 加载它 -> "libnvrtc.so.13: cannot open shared object file"。
# 必须换成与 torch 2.13 + cu129 配套的版本。
uv pip install --reinstall --no-deps "torchcodec==0.16.0+${VLLM_CUDA}" --index-url "https://download.pytorch.org/whl/${VLLM_CUDA}"
uv pip install pandas matplotlib datasets huggingface_hub hf_transfer

python - <<'EOF'
import torch, vllm, transformers
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__)
EOF

mkdir -p "$PROJ/env/versions"
pip freeze > "$PROJ/env/versions/env_vllm_freeze.txt"
python -c "import vllm,torch;print(f'vllm=={vllm.__version__}\ntorch=={torch.__version__}\ncuda_runtime=={torch.version.cuda}')" \
  > "$PROJ/env/versions/env_vllm_summary.txt"
echo "[OK] vLLM env ready at $ENV_VLLM"
