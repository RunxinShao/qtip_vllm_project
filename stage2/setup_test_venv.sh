#!/bin/bash
# Test venv layered on the vLLM env: adds only pytest and the plugins/helpers that
# the quantization and kernel suites import, leaving $ENV_VLLM untouched.
#   sbatch -p short -c 4 --mem=8G -t 1:00:00 stage2/setup_test_venv.sh
#SBATCH --job-name=vllm-test-venv
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -euo pipefail
source "$HOME/qtip_vllm_project/env/common.sh"
VENV=$WORK/venv-vllm-test
rm -rf "$VENV"
"$ENV_VLLM/bin/python" -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q pytest pytest-asyncio pytest-timeout pytest-forked \
  pytest-rerunfailures pytest-shard tblib httpx librosa soundfile
"$VENV/bin/python" -m pytest --version
