#!/bin/bash
# Run every experiment that is still missing on ONE rented Linux GPU machine (Vast.ai, RunPod, ...).
#
#   bash final/cloud/run_all.sh                          # everything (about 3-4 h on an RTX 4090)
#   PHASES="kernels sweep" bash final/cloud/run_all.sh   # speed only (e.g. on an H200)
#   bash final/cloud/run_all.sh --collect                # just pack the results produced so far
#
# What it does, in order (each step runs once; re-running resumes after the last finished step):
#   1. preflight  GPU check (compute capability >= 8.0, as QTIPConfig.get_min_capability), disk, packages
#   2. env        the exact Explorer environment: env/versions/env_vllm_freeze.txt (vLLM 0.32.0+cu129,
#                 torch 2.13.0+cu129, transformers 5.19.0, ...), installed with uv into $WORK/venv
#   3. overlay    the qtip branch of RunxinShao/vllm (commit 47ebd7b = v0.32.0 + one commit) copied over
#                 the installed wheel, exactly like stage2/setup_dev_tree.sh (PYTHONPATH=$WORK/vllm-dev)
#   4. models     the same HuggingFace repos as scripts/download_models.sh (none gated), checked
#                 against the hub's SHA-256 checksums, then scripts/prepare_models.py (shared tokenizer)
#   5. smoke      20 questions on QTIP 2-bit, to fail fast before the long runs
#   6. evals      Q3 accuracy, final/eval/downstream.py (ARC-Challenge, GSM8K 5-shot)
#   7. kernels    per-layer microbenchmark, stage2/bench_kernels.py
#   8. sweep      serving sweep, stage1/sweep_serving.sh (input 128, output 512), as in stages 1-2
#   9. collect    $WORK/results_<tag>_<time>.tar.gz with every result plus environment records
#
# Knobs (environment variables): PHASES ("evals kernels sweep"), EVAL_CONFIGS, SWEEP_CONFIGS,
# REPS (2), CONCURRENCIES ("1 4 16 64"), TAG (from the GPU name, e.g. rtx4090), WORK (default
# /workspace/qtip if /workspace exists, else ~/qtip_work). Needs about 80 GB free disk.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PROJ=$(cd "$HERE/../.." && pwd)
export USER=${USER:-$(id -un)}
export HOME=${HOME:-/root}
if [ -z "${WORK:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then WORK=/workspace/qtip; else WORK=$HOME/qtip_work; fi
fi
export WORK
mkdir -p "$WORK/logs" "$WORK/done"
echo "$WORK" > "$HOME/.qtip_work"          # lets final/cloud/cloud.sh find the run

VLLM_VERSION=0.32.0
VLLM_CUDA=cu129
VLLM_BASE=5df63a7203cdb9328d824a27b682e77c7b9928be     # tag v0.32.0 (the wheel's commit g5df63a720)
QTIP_COMMIT=47ebd7b91d92d5139c31f915b01dda3a0f2d5296   # RunxinShao/vllm, branch qtip
QTIP_REPO_URL=https://github.com/RunxinShao/vllm.git
export ENV_VLLM=$WORK/venv
PHASES=${PHASES:-"evals kernels sweep"}
REPS=${REPS:-2}
CONCURRENCIES=${CONCURRENCIES:-"1 4 16 64"}
FAILED=()

status() { echo "$(date -u +%FT%TZ) $*" > "$WORK/STATUS"; }

# ------------------------------------------------------------------ helpers
step() {   # step <name> <command...>: runs once, a marker in $WORK/done records success
  local name=$1; shift
  if [ -f "$WORK/done/$name" ]; then echo "[skip] $name (finished in an earlier run)"; return 0; fi
  echo; echo "================ $(date -u +%H:%M:%S) UTC  $name"
  status "running $name"
  local t0=$SECONDS
  if "$@"; then
    touch "$WORK/done/$name"; echo "[ok] $name ($(( (SECONDS - t0) / 60 )) min)"; return 0
  fi
  echo "[FAILED] $name ($(( (SECONDS - t0) / 60 )) min)"; FAILED+=("$name"); return 1
}
die() { echo "[STOP] $*"; status "stopped: $*"; collect; exit 1; }
has_phase() { [[ " $PHASES " == *" $1 "* ]]; }

gpu_query() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | head -1 | xargs; }

# common.sh hard-codes WORK=/scratch/$USER/qtip_vllm (Explorer). Point that path at $WORK so every
# team script runs unchanged.
link_scratch() {
  local target=/scratch/$USER/qtip_vllm
  if [ -L "$target" ] || [ ! -e "$target" ]; then
    mkdir -p "/scratch/$USER" && ln -sfn "$WORK" "$target"
  fi
  [ "$(cd "$target" && pwd -P)" = "$(cd "$WORK" && pwd -P)" ] || { echo "$target exists and is not $WORK"; return 1; }
}

# ------------------------------------------------------------------ 1. preflight
preflight() {
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: not a GPU machine?"; return 1; }
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv | tee "$WORK/logs/gpu.csv"
  local cc mem drv
  cc=$(gpu_query compute_cap); mem=$(gpu_query memory.total); drv=$(gpu_query driver_version)
  if [ -z "$cc" ] || [ "$cc" = "[N/A]" ]; then
    echo "[warn] this nvidia-smi cannot report compute capability; torch checks it in the env step"
  else awk -v c="$cc" 'BEGIN { exit !(c >= 8.0) }' || {
    echo "compute capability $cc < 8.0. QTIP needs 8.0+: A100, A10, L4, L40S, RTX 30xx/40xx/50xx, H100, H200."
    echo "T4, V100 and P100 cannot run it."; return 1; }
  fi
  [ "${drv%%.*}" -ge 525 ] || { echo "driver $drv is too old for CUDA 12.x"; return 1; }
  [ "${drv%%.*}" -ge 570 ] || echo "[warn] driver $drv is older than 570 (CUDA 12.8); CUDA 12.9 runs through minor-version compatibility only"
  local free_gb
  free_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
  echo "GPU memory ${mem} MiB, driver $drv, free disk ${free_gb} GB in $WORK, $(nproc) CPUs, $(free -g | awk '/Mem:/ {print $2}') GB RAM"
  [ "$free_gb" -ge 60 ] || { echo "need at least 60 GB free in $WORK (80 GB with BF16)"; return 1; }
  # Triton compiles a small C launcher at first use, so a C compiler is required.
  local missing=()
  for c in git curl gcc setsid; do command -v $c >/dev/null || missing+=($c); done
  if [ ${#missing[@]} -gt 0 ]; then
    echo "installing missing system packages for: ${missing[*]}"
    [ "$(id -u)" = 0 ] || { echo "not root: install ${missing[*]} first"; return 1; }
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq git curl ca-certificates gcc g++ util-linux procps >/dev/null || return 1
  fi
  { uname -a; cat /etc/os-release 2>/dev/null; lscpu 2>/dev/null | head -20; free -g; df -h "$WORK"; } > "$WORK/logs/system.txt"
}

# ------------------------------------------------------------------ 2. environment
setup_env() {
  if ! command -v uv >/dev/null && [ ! -x "$WORK/bin/uv" ]; then
    mkdir -p "$WORK/bin"
    # uv from PyPI if a Python with pip exists, otherwise astral's official installer
    if command -v python3 >/dev/null && python3 -m pip --version >/dev/null 2>&1; then
      python3 -m pip install -q --target "$WORK/bin/uvpkg" "uv==0.13.8" && ln -sf "$WORK/bin/uvpkg/bin/uv" "$WORK/bin/uv"
    fi
    [ -x "$WORK/bin/uv" ] || curl -LsSf https://astral.sh/uv/0.13.8/install.sh | env UV_INSTALL_DIR="$WORK/bin" INSTALLER_NO_MODIFY_PATH=1 sh
  fi
  export PATH=$WORK/bin:$PATH
  uv --version || return 1
  # uv's own CPython 3.12 (includes the headers Triton needs), same minor version as on Explorer
  [ -x "$ENV_VLLM/bin/python" ] || uv venv -q --python 3.12 --python-preference only-managed "$ENV_VLLM" || return 1
  export VIRTUAL_ENV=$ENV_VLLM
  local idx=(--extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${VLLM_CUDA}"
             --extra-index-url "https://download.pytorch.org/whl/${VLLM_CUDA}" --index-strategy unsafe-best-match)
  if ! uv pip install --python "$ENV_VLLM/bin/python" -r "$PROJ/env/versions/env_vllm_freeze.txt" "${idx[@]}"; then
    echo "[warn] exact freeze did not install; falling back to env/setup_vllm_env.sh's commands"
    uv pip install --python "$ENV_VLLM/bin/python" "vllm==${VLLM_VERSION}+${VLLM_CUDA}" "${idx[@]}" || return 1
    uv pip install --python "$ENV_VLLM/bin/python" --reinstall --no-deps "torchcodec==0.16.0+${VLLM_CUDA}" \
      --index-url "https://download.pytorch.org/whl/${VLLM_CUDA}" || return 1
    uv pip install --python "$ENV_VLLM/bin/python" pandas matplotlib "datasets==5.2.0" "transformers==5.19.0" \
      "huggingface_hub==2.4.0" hf_transfer "${idx[@]}" || return 1
  fi
  "$ENV_VLLM/bin/python" - <<'EOF' || return 1
import torch, vllm, transformers
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| gpu", torch.cuda.get_device_name())
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability() >= (8, 0), "QTIP needs compute capability 8.0+"
EOF
  uv pip freeze --python "$ENV_VLLM/bin/python" > "$WORK/logs/pip_freeze.txt"
  norm() { awk -F'==' '{ n = tolower($1); gsub(/[-_.]+/, "-", n); print n "==" $2 }' "$1" | sort; }
  diff <(norm "$PROJ/env/versions/env_vllm_freeze.txt") <(norm "$WORK/logs/pip_freeze.txt") \
    > "$WORK/logs/freeze_diff.txt" && echo "environment identical to Explorer's freeze" \
    || echo "[note] differences from Explorer's freeze in logs/freeze_diff.txt"
  return 0
}

# ------------------------------------------------------------------ 3. qtip branch overlay
overlay() {
  local installed src dev
  installed=$(env -u PYTHONPATH "$ENV_VLLM/bin/python" -c "import os, vllm; print(os.path.dirname(vllm.__file__))") || return 1
  grep -q "commit_id = 'g5df63a720'" "$installed/_version.py" || { echo "installed vLLM is not v0.32.0 (g5df63a720)"; return 1; }
  src=$WORK/vllm-qtip-src
  if [ ! -d "$src/.git" ]; then
    git clone -q --filter=blob:none --depth 5 --single-branch --branch qtip --no-checkout "$QTIP_REPO_URL" "$src" || return 1
  fi
  git -C "$src" cat-file -e "${QTIP_COMMIT}^{commit}" 2>/dev/null || git -C "$src" fetch -q --depth 5 origin "$QTIP_COMMIT" || return 1
  git -C "$src" cat-file -e "${VLLM_BASE}^{commit}" 2>/dev/null || git -C "$src" fetch -q --deepen 20 origin qtip || return 1
  git -C "$src" diff --name-status "$VLLM_BASE" "$QTIP_COMMIT" | tee "$WORK/logs/qtip_branch_files.txt"
  dev=$WORK/vllm-dev.tmp
  rm -rf "$dev"; mkdir -p "$dev"
  cp -a "$installed" "$dev/vllm"
  local st p1 p2
  while read -r st p1 p2; do
    case $st in
      R*) [[ $p1 == vllm/* ]] && rm -f "$dev/$p1"; p1=$p2 ;;
      D)  [[ $p1 == vllm/* ]] && rm -f "$dev/$p1"; continue ;;
    esac
    [[ $p1 == vllm/* ]] || continue
    mkdir -p "$(dirname "$dev/$p1")"
    git -C "$src" show "$QTIP_COMMIT:$p1" > "$dev/$p1" || return 1
    echo "overlay: $p1"
  done < "$WORK/logs/qtip_branch_files.txt"
  find "$dev" -name __pycache__ -prune -exec rm -rf {} +
  rm -rf "$WORK/vllm-dev"; mv "$dev" "$WORK/vllm-dev"
  PYTHONPATH=$WORK/vllm-dev "$ENV_VLLM/bin/python" - <<EOF || return 1
import vllm
from vllm.model_executor.layers.quantization.qtip import QTIPConfig
assert vllm.__file__.startswith("$WORK/vllm-dev"), vllm.__file__
print("qtip branch active:", vllm.__file__, "| min capability", QTIPConfig.get_min_capability())
EOF
}

# ------------------------------------------------------------------ 4. models
download_models() {
  export HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
  local hf=$ENV_VLLM/bin/hf
  dl() { echo ">>> $1 -> $2"; "$hf" download "$1" --local-dir "$2" "${@:3}" >/dev/null || return 1; }
  dl relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit "$M_QTIP2" || return 1
  dl relaxml/Llama-3.1-8b-Instruct-QTIP-3Bit "$M_QTIP3" || return 1
  dl relaxml/Llama-3.1-8b-Instruct-QTIP-4Bit "$M_QTIP4" || return 1
  dl hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 "$M_AWQ4" || return 1
  if [ "$WANT_BF16" = 1 ]; then
    dl unsloth/Meta-Llama-3.1-8B-Instruct "$M_BF16" || return 1      # non-gated mirror, as on Explorer
  else
    dl unsloth/Meta-Llama-3.1-8B-Instruct "$M_BF16" --include "*.json" || return 1   # prepare_models.py needs config.json
  fi
  "$ENV_VLLM/bin/python" "$PROJ/final/cloud/verify_models.py" "$WORK/logs/model_revisions.json" \
    relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit "$M_QTIP2" relaxml/Llama-3.1-8b-Instruct-QTIP-3Bit "$M_QTIP3" \
    relaxml/Llama-3.1-8b-Instruct-QTIP-4Bit "$M_QTIP4" hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 "$M_AWQ4" \
    unsloth/Meta-Llama-3.1-8B-Instruct "$M_BF16" || return 1
  "$ENV_VLLM/bin/python" "$PROJ/scripts/prepare_models.py" || return 1
}

# ------------------------------------------------------------------ 5-8. experiments
eval_one() {   # eval_one <config> [limit] [out_dir]
  local cfg=$1 limit=${2:-} out=${3:-$PROJ/final/eval/results/$TAG}
  mkdir -p "$out" "$PROJ/final/eval/logs/$TAG"
  "$ENV_VLLM/bin/python" "$PROJ/final/eval/downstream.py" --model "${PATHS[$cfg]}" --name "$cfg" --out "$out" \
    ${limit:+--limit $limit} 2>&1 | tee "$PROJ/final/eval/logs/$TAG/downstream_${cfg}${limit:+_smoke}.log"
  [ -f "$out/$cfg.json" ]
}
kernels() {
  "$ENV_VLLM/bin/python" "$PROJ/stage2/bench_kernels.py" --out "$PROJ/stage2/results/kernels_$TAG.json" \
    2>&1 | tee "$WORK/logs/kernels_$TAG.log"
  [ -s "$PROJ/stage2/results/kernels_$TAG.json" ]
}
sweep_one() {
  ( export PATH=$ENV_VLLM/bin:$PATH RESULTS=$PROJ/stage2/results/$TAG REPS CONCURRENCIES KV_PROBE_UTIL
    mkdir -p "$RESULTS/logs"
    bash "$PROJ/stage1/sweep_serving.sh" "$1" "${PATHS[$1]}" )
  compgen -G "$PROJ/stage2/results/$TAG/sweep/$1/c*_rep1.json" >/dev/null
}

# ------------------------------------------------------------------ 9. collect
collect() {
  [ -n "${TAG:-}" ] || TAG=${TAG_GUESS:-unknown}
  local runs=$PROJ/final/cloud/runs/$TAG stamp tarball
  mkdir -p "$runs"
  nvidia-smi -q > "$WORK/logs/nvidia-smi-q.txt" 2>/dev/null
  cp -f "$WORK"/logs/*.txt "$WORK"/logs/*.csv "$WORK"/logs/*.json "$WORK"/logs/*.log "$runs/" 2>/dev/null
  [ -d "$PROJ/final/eval/results/$TAG" ] && "$ENV_VLLM/bin/python" "$PROJ/final/eval/summarize.py" \
    "$PROJ/final/eval/results/$TAG" > "$PROJ/final/eval/results/$TAG/summary.md" 2>/dev/null
  stamp=$(date -u +%Y%m%dT%H%MZ)
  tarball=$WORK/results_${TAG}_${stamp}.tar.gz
  ( cd "$PROJ" && tar czf "$tarball" --ignore-failed-read \
      $(ls -d "final/eval/results/$TAG" "final/eval/logs/$TAG" "stage2/results/$TAG" \
              "stage2/results/kernels_$TAG.json" "final/cloud/runs/$TAG" 2>/dev/null) )
  echo "[collect] $tarball ($(du -h "$tarball" | cut -f1))"
}

# ------------------------------------------------------------------ main
TAG_GUESS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 \
  | tr 'A-Z' 'a-z' | sed -E 's/nvidia//; s/geforce//; s/-?[0-9]+gb//; s/[^a-z0-9]//g')
export TAG=${TAG:-$TAG_GUESS}
if [ "${1:-}" = "--collect" ]; then
  link_scratch >/dev/null 2>&1; source "$PROJ/env/common.sh" >/dev/null 2>&1; collect; exit 0
fi

exec > >(tee -a "$WORK/logs/run_all.log") 2>&1
echo "######## run_all.sh  $(date -u +%FT%TZ)  tag=$TAG  work=$WORK  phases=$PHASES"
link_scratch || die "cannot create /scratch/$USER/qtip_vllm"
source "$PROJ/env/common.sh"            # HF_HOME, MODELS, M_*, TOKENIZER_DIR, VLLM_USE_FLASHINFER_SAMPLER=0
# Explorer jobs had no system CUDA toolkit (the wheels bring their own CUDA 12.9 runtime). Hide an
# image's toolkit (e.g. Vast's CUDA 13.x in /usr/local/cuda) so nothing JIT-compiles against it.
unset CUDA_HOME CUDA_PATH
PATH=$(printf %s "$PATH" | tr ':' '\n' | grep -v '^/usr/local/cuda' | paste -sd: -)
declare -A PATHS=([bf16]=$M_BF16 [awq4]=$M_AWQ4 [qtip2]=$M_QTIP2 [qtip3]=$M_QTIP3 [qtip4]=$M_QTIP4)

step preflight preflight || die "preflight failed"
MEM_MIB=$(gpu_query memory.total)
MEM_GB=$(( MEM_MIB / 1024 ))
WANT_BF16=$([ "$MEM_MIB" -ge 22000 ] && echo 1 || echo 0)   # BF16 weights are 16.07 GB
[ "$WANT_BF16" = 1 ] || echo "[note] ${MEM_GB} GB GPU: BF16 (16 GB of weights) does not fit; skipping BF16"
DEFAULT_CONFIGS="qtip2 $([ "$WANT_BF16" = 1 ] && echo bf16) awq4 qtip4 qtip3"
EVAL_CONFIGS=${EVAL_CONFIGS:-$DEFAULT_CONFIGS}
SWEEP_CONFIGS=${SWEEP_CONFIGS:-$DEFAULT_CONFIGS}
# 0.85 is the A100 default; a 24 GB card needs 0.90 to hold BF16 plus a useful KV cache
export EVAL_GPU_UTIL=${EVAL_GPU_UTIL:-$([ "$MEM_GB" -le 32 ] && echo 0.90 || echo 0.85)}
# Stage 1 probed a 24 GB budget on an 80 GB A100 (0.30). Same 24 GB budget here, capped at 0.90.
export KV_PROBE_UTIL=${KV_PROBE_UTIL:-$(awk -v m="$MEM_MIB" 'BEGIN { u = 24576 / m; if (u > 0.90) u = 0.90; printf "%.2f", u }')}

step env setup_env || die "environment setup failed"
export PATH=$WORK/bin:$ENV_VLLM/bin:$PATH
step overlay overlay || die "qtip branch overlay failed"
export PYTHONPATH=$WORK/vllm-dev
step models download_models || die "model download or checksum failed"

if has_phase evals; then
  step smoke eval_one qtip2 20 "$WORK/smoke" || die "smoke test failed: see final/eval/logs/$TAG/downstream_qtip2_smoke.log"
  for cfg in $EVAL_CONFIGS; do step "eval_$cfg" eval_one "$cfg"; done
  collect
fi
if has_phase kernels; then step "kernels_$TAG" kernels; collect; fi
if has_phase sweep; then
  for cfg in $SWEEP_CONFIGS; do step "sweep_$cfg" sweep_one "$cfg"; done
fi
collect
if [ ${#FAILED[@]} -eq 0 ]; then
  status "finished ok"
  echo "######## finished OK. Fetch the results, then DESTROY the instance in the provider's console."
else
  status "finished with failures: ${FAILED[*]}"
  echo "######## finished with failures: ${FAILED[*]} (see $WORK/logs/run_all.log)"
fi
[ -f "$PROJ/final/eval/results/$TAG/summary.md" ] && cat "$PROJ/final/eval/results/$TAG/summary.md"
