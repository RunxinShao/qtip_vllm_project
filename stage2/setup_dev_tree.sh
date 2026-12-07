#!/bin/bash
# vLLM development copy without compiling: the installed v0.32.0 wheel (same
# commit as the branch) copied to $WORK/vllm-dev, so the branch's Python files
# can be synced over it. Equivalent to VLLM_USE_PRECOMPILED=1.
#   sbatch -p short -c 4 --mem=8G -t 2:00:00 stage2/setup_dev_tree.sh
# Sync the branch from the laptop (vllm-qtip/):
#   rsync -a vllm tests pyproject.toml explorer:/scratch/$USER/qtip_vllm/vllm-dev/
# Use it with:  cd $WORK/vllm-dev && PYTHONPATH=$PWD $ENV_VLLM/bin/python ...
#SBATCH --job-name=vllm-dev
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -euo pipefail
source "$HOME/qtip_vllm_project/env/common.sh"
INSTALLED=$ENV_VLLM/lib/python3.12/site-packages/vllm
grep -q "commit_id = 'g5df63a720'" "$INSTALLED/_version.py"
rm -rf "$WORK/vllm-dev.tmp"
mkdir -p "$WORK/vllm-dev.tmp"
cp -a "$INSTALLED" "$WORK/vllm-dev.tmp/vllm"
find "$WORK/vllm-dev.tmp" -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$WORK/vllm-dev"
mv "$WORK/vllm-dev.tmp" "$WORK/vllm-dev"
echo done
