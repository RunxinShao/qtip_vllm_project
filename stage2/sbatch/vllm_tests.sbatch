#!/bin/bash
# vLLM test suites on the QTIP branch ($WORK/vllm-dev, synced from vllm-qtip/).
#   sbatch stage2/sbatch/vllm_tests.sbatch
#   sbatch --export=ALL,TESTS="tests/kernels/quantization/test_qtip.py" stage2/sbatch/vllm_tests.sbatch
#SBATCH --job-name=vllm-tests
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
source "$HOME/qtip_vllm_project/env/common.sh"
cd "$WORK/vllm-dev"
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name --format=csv,noheader
TESTS=${TESTS:-"tests/kernels/quantization/test_qtip.py tests/quantization/test_qtip.py"}
"$WORK/venv-vllm-test/bin/python" -m pytest -v -p no:cacheprovider $TESTS
