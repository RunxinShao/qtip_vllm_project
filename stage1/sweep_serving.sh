#!/bin/bash
# 对一个模型配置做并发扫描：
#   for rep in 1..REPS:
#       启动 vllm serve（每轮重启，避免上一轮的缓存/预热影响）
#       for C in CONCURRENCIES: vllm bench serve --max-concurrency C
#       抓取 /metrics（KV block 数、抢占次数），关闭 server
#   另外做一次"固定显存预算"的 KV 容量探测（KV_PROBE_UTIL），模拟一张小显存卡。
#
# 用法：bash stage1/sweep_serving.sh <配置名> <模型目录>
set -uo pipefail
NAME=$1; MODEL=$2
source "$(dirname "$0")/../env/common.sh"

REPS=${REPS:-3}
CONCURRENCIES=${CONCURRENCIES:-"1 4 16 64 128"}
INPUT_LEN=${INPUT_LEN:-128}            # decode 为主的负载：短输入、长输出
OUTPUT_LEN=${OUTPUT_LEN:-512}
GPU_UTIL=${GPU_UTIL:-0.90}
KV_PROBE_UTIL=${KV_PROBE_UTIL:-0.30}   # A100-80GB * 0.30 ≈ 24GB，近似一张 24GB 消费级卡的预算
MAX_LEN=${MAX_LEN:-4096}
PORT=${PORT:-$((18000 + RANDOM % 1000))}
RESULTS=${RESULTS:-$PROJ/stage1/results}   # 第 2 阶段用 RESULTS=$PROJ/stage2/results
OUT=$RESULTS/sweep/$NAME
LOGS=$RESULTS/logs
mkdir -p "$OUT" "$LOGS"

start_server() {   # start_server <gpu_util> <log>
  # setsid：server 和它的 EngineCore 子进程在同一个进程组里，stop_server 能一次全部杀掉
  setsid vllm serve "$MODEL" --served-model-name "$NAME" --tokenizer "$TOKENIZER_DIR" \
    --port $PORT --max-model-len $MAX_LEN --gpu-memory-utilization $1 \
    --no-enable-prefix-caching --seed 0 > "$2" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 360); do                       # 最多等 30 分钟（有的节点读权重很慢，加上编译 / 抓 CUDA graph）
    curl -sf --noproxy "*" http://127.0.0.1:$PORT/health >/dev/null && return 0
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died, see $2"; tail -50 "$2"; return 1; }
    sleep 5
  done
  echo "server timeout"; stop_server; return 1      # 超时也必须杀掉，否则它会一直占着显存，下一个配置起不来
}
stop_server() {
  [ -n "${SERVER_PID:-}" ] || return 0
  # 杀整个进程组。只杀 vllm serve 主进程会留下 EngineCore 子进程继续占着显存，
  # 下一个配置就会因为显存不足起不来（实测踩坑）
  kill -- -$SERVER_PID 2>/dev/null; sleep 5; kill -9 -- -$SERVER_PID 2>/dev/null
  wait $SERVER_PID 2>/dev/null; SERVER_PID=""; sleep 3
}
trap stop_server EXIT

kv_from_log() {    # 从启动日志里抓 KV cache 容量
  grep -E "GPU KV cache size|Maximum concurrency|num_gpu_blocks|# GPU blocks" "$1" | sed 's/^.*\] //' | head -5
}

# ---------- 1) 主扫描 ----------
for rep in $(seq 1 $REPS); do
  log=$LOGS/server_${NAME}_rep${rep}.log
  start_server $GPU_UTIL "$log" || exit 1
  [ $rep = 1 ] && kv_from_log "$log" | tee "$OUT/kv_cache_util${GPU_UTIL}.txt"
  # 预热：跑一小批请求，触发各种 lazy 初始化，不计入结果
  vllm bench serve --backend vllm --base-url http://127.0.0.1:$PORT --model "$NAME" --tokenizer "$TOKENIZER_DIR" \
    --dataset-name random --random-input-len $INPUT_LEN --random-output-len 32 --num-prompts 16 \
    --max-concurrency 16 --ignore-eos --seed 123 > /dev/null 2>&1
  for C in $CONCURRENCIES; do
    f=$OUT/c${C}_rep${rep}.json
    [ -f "$f" ] && { echo "skip $f"; continue; }
    N=$(( C * 4 < 32 ? 32 : C * 4 ))               # 每档至少 32 个请求，保证统计量
    echo ">>> $NAME rep=$rep concurrency=$C num_prompts=$N"
    vllm bench serve --backend vllm --base-url http://127.0.0.1:$PORT --model "$NAME" --tokenizer "$TOKENIZER_DIR" \
      --dataset-name random --random-input-len $INPUT_LEN --random-output-len $OUTPUT_LEN \
      --num-prompts $N --max-concurrency $C --ignore-eos --seed $rep \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      --save-result --result-dir "$OUT" --result-filename "c${C}_rep${rep}.json" \
      --metadata config=$NAME rep=$rep input_len=$INPUT_LEN output_len=$OUTPUT_LEN \
      2>&1 | tail -30
  done
  curl -s --noproxy "*" http://127.0.0.1:$PORT/metrics | grep -E "^vllm:(cache_config_info|num_preemptions)" > "$OUT/metrics_rep${rep}.txt"
  stop_server
done

# ---------- 2) 固定显存预算下的 KV 容量探测 ----------
log=$LOGS/server_${NAME}_kvprobe.log
if start_server $KV_PROBE_UTIL "$log"; then
  kv_from_log "$log" | tee "$OUT/kv_cache_util${KV_PROBE_UTIL}.txt"
  curl -s --noproxy "*" http://127.0.0.1:$PORT/metrics | grep -E "^vllm:cache_config_info" >> "$OUT/kv_cache_util${KV_PROBE_UTIL}.txt"
  stop_server
fi
echo "[done] $NAME"
