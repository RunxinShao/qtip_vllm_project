#!/bin/bash
# vLLM's own test suites that cover the code paths the QTIP branch touches,
# run against the branch (MODE=dev) and against unmodified v0.32.0 (MODE=base),
# so environment-caused failures can be told apart from regressions.
#   sbatch stage2/sbatch/regression.sbatch
#   sbatch --export=ALL,MODE=base stage2/sbatch/regression.sbatch
#SBATCH --job-name=vllm-regress
#SBATCH --partition=gpu,gpu-short,sharing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
source "$HOME/qtip_vllm_project/env/common.sh"
MODE=${MODE:-dev}
if [ "$MODE" = dev ]; then
  cd "$WORK/vllm-dev"; export PYTHONPATH=$PWD
else
  # tests/ only, no vllm/ next to it: imports resolve to the installed v0.32.0
  mkdir -p "$WORK/vllm-base-tests"
  rsync -a --delete "$WORK/vllm-dev/tests" "$WORK/vllm-dev/pyproject.toml" "$WORK/vllm-base-tests/"
  rm -f "$WORK/vllm-base-tests/tests/quantization/test_qtip.py" \
        "$WORK/vllm-base-tests/tests/kernels/quantization/test_qtip.py"
  cd "$WORK/vllm-base-tests"; unset PYTHONPATH
fi
nvidia-smi --query-gpu=name --format=csv,noheader
"$WORK/venv-vllm-test/bin/python" -c "import vllm, os; print('vllm from', os.path.dirname(vllm.__file__))"
TESTS=${TESTS:-"tests/quantization/test_register_quantization_config.py
  tests/quantization/test_quantization_config_args.py tests/quantization/test_config_utils.py
  tests/config/test_model_arch_config.py tests/test_config.py tests/test_quantization_revision_pin.py
  tests/transformers_utils tests/kernels/quantization/test_hadacore.py"}
"$WORK/venv-vllm-test/bin/python" -m pytest -q -p no:cacheprovider -rfE --timeout=900 $TESTS 2>&1 | tail -60
