#!/bin/bash
# 环境 B：QTIP 官方仓库。严格按它的 requirements.txt（torch 2.4.0 + transformers 4.45.2），
# 再自己编译两个 CUDA 扩展：fast-hadamard-transform（做 Hadamard 变换）和 qtip-kernels（解码+矩阵向量乘）。
set -euo pipefail
source "$(dirname "$0")/common.sh"

module load anaconda3/2024.06
module load cuda/12.1.1                # 编译需要 nvcc，版本与 torch 2.4.0+cu121 对齐
eval "$(conda shell.bash hook)"

if [ ! -x "$ENV_QTIP/bin/python" ]; then
  conda create -y -p "$ENV_QTIP" python=3.11
fi
conda activate "$ENV_QTIP"

# 计算节点没有/不一定有我们要的 GPU，所以显式告诉编译器为哪些架构生成代码：
#   8.0 = A100，9.0 = H100/H200
export TORCH_CUDA_ARCH_LIST="8.0;9.0"
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}

pip install -U pip "setuptools==69.5.1" wheel ninja packaging
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

cd "$QTIP_REPO"
# requirements.txt 里除 torch 和 fast_hadamard_transform 以外的包
grep -v -E "^(torch|fast_hadamard_transform)==" requirements.txt > /tmp/qtip_req_$$.txt
pip install -r /tmp/qtip_req_$$.txt

# fast-hadamard-transform：PyPI 上 1.0.4.post1 的 sdist 漏打包了 csrc/*.cpp，且 GitHub 没有 torch2.4+cp311 的预编译 wheel，
# `pip install fast_hadamard_transform==1.0.4.post1` 会报 "csrc/fast_hadamard_transform.cpp missing"。
# 所以直接从 GitHub 同一个 tag 的源码编译。
python -c "import fast_hadamard_transform" 2>/dev/null || \
  FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE pip install --no-build-isolation \
    "git+https://github.com/Dao-AILab/fast-hadamard-transform.git@v1.0.4.post1"

# QTIP 自己的 CUDA kernel（2/3/4-bit 的 decompress + matvec）
cd "$QTIP_REPO/qtip-kernels"
python setup.py install

python - <<'EOF'
import torch, transformers, fast_hadamard_transform, qtip_kernels
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__)
print("fast_hadamard_transform OK, qtip_kernels OK:", [n for n in dir(qtip_kernels) if not n.startswith('_')][:8])
EOF

mkdir -p "$PROJ/env/versions"
pip freeze > "$PROJ/env/versions/env_qtip_freeze.txt"
( echo "qtip_commit==$(git -C "$QTIP_REPO" rev-parse HEAD)"; \
  python -c "import torch,transformers;print(f'torch=={torch.__version__}\ncuda_runtime=={torch.version.cuda}\ntransformers=={transformers.__version__}')"; \
  nvcc --version | tail -1 ) > "$PROJ/env/versions/env_qtip_summary.txt"
echo "[OK] QTIP env ready at $ENV_QTIP"
