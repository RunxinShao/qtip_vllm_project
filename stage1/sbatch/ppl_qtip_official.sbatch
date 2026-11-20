#!/bin/bash
# 用 QTIP 官方 eval/eval_ppl.py（一行不改）测 BF16 与 QTIP 2/3/4-bit 的 perplexity，ctx=8192（与论文 Table 8 一致）。
#   sbatch stage1/sbatch/ppl_qtip_official.sbatch
#   只测部分模型：sbatch --export=ALL,CONFIGS="qtip2 qtip4" stage1/sbatch/ppl_qtip_official.sbatch
#SBATCH --job-name=ppl-qtip
# 两个分区都可以排；时限 <2h 更容易被 SLURM backfill 提前调度
#SBATCH --partition=gpu,gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:59:00
#SBATCH --output=/scratch/%u/qtip_vllm/logs/%x_%j.out
set -uo pipefail
cd "$HOME/qtip_vllm_project"
source env/common.sh
activate_env "$ENV_QTIP"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv | tee stage1/results/logs/gpu_${SLURM_JOB_ID}.csv

SEQLEN=${SEQLEN:-8192}
OUT=stage1/results/ppl; mkdir -p $OUT stage1/results/logs

# 1) 存下评测 token（之后 vLLM 端用同一份 token；两边各 dump 一次再比 sha256）
[ -f $WORK/ppl_tokens/qtip_env/meta_${SEQLEN}.json ] || \
  python stage1/dump_ppl_tokens.py --out $WORK/ppl_tokens/qtip_env --seqlen $SEQLEN

# 2) 官方评测脚本。它必须在 QTIP 仓库根目录运行（import lib.*, model.*）
declare -A PATHS=([bf16]=$M_BF16 [qtip4]=$M_QTIP4 [qtip3]=$M_QTIP3 [qtip2]=$M_QTIP2)
for cfg in ${CONFIGS:-bf16 qtip4 qtip3 qtip2}; do
  log=$PROJ/stage1/results/logs/ppl_qtip_official_${cfg}_ctx${SEQLEN}.log
  if grep -q "c4 perplexity" "$log" 2>/dev/null; then echo "skip $cfg (done)"; continue; fi
  echo "=== $cfg : ${PATHS[$cfg]}"
  ( cd "$QTIP_REPO" && python -m eval.eval_ppl --hf_path "${PATHS[$cfg]}" --seqlen $SEQLEN ) 2>&1 \
    | tr '\r' '\n' | grep -v "avg_loss" | tee "$log"
  # 把 glog 的 "wikitext2 perplexity: 6.50" 解析成 JSON
  python - "$log" "$cfg" "${PATHS[$cfg]}" "$SEQLEN" "$OUT" <<'EOF'
import json, re, sys
log, cfg, path, seqlen, out = sys.argv[1:]
txt = open(log).read()
res = {"name": cfg, "model": path, "seqlen": int(seqlen), "backend": "qtip_official_eval_ppl"}
for ds in ("wikitext2", "c4"):
    m = re.search(rf"{ds} perplexity: ([0-9.]+)", txt)
    if m: res[ds] = {"ppl": float(m.group(1))}
json.dump(res, open(f"{out}/qtip_official_{cfg}_ctx{seqlen}.json", "w"), indent=2)
print(res)
EOF
done
