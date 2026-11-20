# 第 5 章 vLLM serving 基准测试：TPOT–并发曲线与 KV 容量

## 5.1 要回答什么

中期要拿出"BF16 与 4-bit 的 TPOT–并发曲线"。它是 H2/H3 的雏形：

- 低并发时（batch 小，受带宽限制），4-bit 的 TPOT 应该明显低于 BF16，比值接近读取字节数之比（第 1 章：15.0 GB vs 4.7 GB，约 3.2 倍）；
- 并发升高后，BF16 也逐渐变成受算力限制，4-bit 的优势应该缩小，甚至因为反量化开销而反超。

中期还没有 vLLM 版的 QTIP，所以 4-bit 先用社区 AWQ（vLLM 内用 **Marlin** kernel，是目前最快的 W4A16 kernel 之一）。原计划还有社区 GPTQ，但它是 `desc_act=True` 格式，vLLM 0.32 已拒绝加载（第 4 章），要等第 2 阶段自己量化。到第 4 阶段，把 QTIP 加进同一张图。

## 5.2 指标

`vllm bench serve` 对每个请求记录时间戳，然后汇总：

| 指标 | 定义 | 主要反映 |
|---|---|---|
| TTFT | 请求发出 → 收到第 1 个 token | 排队 + prefill |
| **TPOT** | (端到端时间 − TTFT) / (输出 token 数 − 1)，每个请求一个值，再取中位数/P99 | **decode 一步的时间**（包括与其他请求共享 batch 的影响） |
| ITL | 相邻两个 token 的到达间隔 | 与 TPOT 相近，更能看出抖动 |
| 输出吞吐 | 全部输出 token / 总时长 | 系统容量 |

**TPOT 与吞吐的关系**：并发 C 时，大致有 吞吐 ≈ C / TPOT。TPOT 随 C 上升得越慢，吞吐就越高。

## 5.3 实验设计（`stage1/sweep_serving.sh`）

```
for rep in 1 2 3:
    启动 vllm serve（每轮都重启）
    预热：16 个短请求，不计入结果
    for C in 1 4 16 64 128:
        vllm bench serve --max-concurrency C --num-prompts max(32, 4C)
    读取 /metrics（KV block 数、累计抢占次数）
    关闭 server
单独再启动一次 gpu_memory_utilization=0.30 的 server，只读 KV 容量
```

逐项说明为什么这样设计：

1. **负载 = random 数据集，输入 128、输出 512，`--ignore-eos`**。decode 为主（大纲 4d 的第一组负载）。`--ignore-eos` 强制每个请求都生成满 512 个 token，否则模型提前结束会让不同配置的输出长度不同，没法比。
2. **用 `--max-concurrency` 控制并发，而不是 `--request-rate`**。max-concurrency=C 表示系统里最多同时有 C 个请求，一个结束就补一个，等价于"batch 大小约为 C"。这正对应 roofline 里的 B。request-rate 控制的是到达率，batch 大小会随机波动。
3. **每档至少 32 个请求、并发 C 时 4C 个**：让每档都有足够的样本算中位数和 P99，也让稳态时间远长于开头的爬坡和结尾的收尾阶段。
4. **重复 3 次，每次重启 server**：报均值 ± 标准差。重启可以消除上一轮残留状态的影响。
5. **关闭 prefix caching**：random 数据集本来就没有公共前缀，显式关闭可以确保没有任何缓存命中让吞吐虚高（大纲规范）。
6. **预热**：首批请求会触发 lazy 初始化、cuBLAS 选择算法等，不能计入。
7. **所有配置同一张卡（A100-80GB，同一个作业内）、同一 vLLM 版本、同一负载、同一个 tokenizer**：只有量化格式不同。

服务端命令：

```bash
vllm serve $MODEL --served-model-name awq4 --tokenizer $TOKENIZER_DIR \
  --max-model-len 4096 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --seed 0
```

vLLM 会根据模型 config 里的 `quantization_config` 自动识别 AWQ/GPTQ，并在 sm80+ 上自动选择 `awq_marlin` / `gptq_marlin` kernel。启动日志里会打印出来，汇报时可以引用。

客户端命令：

```bash
vllm bench serve --backend vllm --base-url http://127.0.0.1:$PORT --model awq4 --tokenizer $TOKENIZER_DIR \
  --dataset-name random --random-input-len 128 --random-output-len 512 --ignore-eos \
  --num-prompts 256 --max-concurrency 64 --seed 1 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir ... --result-filename c64_rep1.json
```

## 5.4 KV block 数从哪里来

启动日志里有两行（不同版本措辞略有不同）：

```
GPU KV cache size: 1,xxx,xxx tokens
Maximum concurrency for 4,096 tokens per request: xxx.xxx
```

block 数 = tokens / block_size（默认 16）。`/metrics` 接口里的 `vllm:cache_config_info{num_gpu_blocks="..."}` 也会给出这个值。脚本两处都抓，以 `/metrics` 为准。

**为什么还要测 0.30 的显存比例？** 实际跑在 A100-80GB 上（见第 2 章），用 0.9 的比例时 KV cache 有 50 多 GB，BF16 和 4-bit 在这个负载下都用不完，容量效应体现不出来。0.30 × 80 GB = 24 GB，正好模拟一张 24 GB 的消费级卡（如 RTX 4090）：BF16 扣掉约 16 GB 权重和激活后，只剩很少的空间给 KV；4-bit 权重只有约 5.7 GB，剩下的空间多得多。这个对比能说明"量化让同一张卡能服务更多并发"。

## 5.5 结果

> 原始 JSON 在 `stage1/results/sweep/<配置>/c<并发>_rep<次>.json`，汇总表在 `stage1/results/summary_sweep.md`，图在 `stage1/figures/tpot_throughput_vs_concurrency.png` 和 `speedup_vs_concurrency.png`。

### 实测结果（2026-11-16，A100-SXM4-80GB，vLLM 0.32.0，3 次重复的均值 ± 标准差）

| 并发 | BF16 TPOT (ms) | AWQ W4 TPOT (ms) | **加速比** | BF16 吞吐 (tok/s) | AWQ 吞吐 (tok/s) | BF16 TTFT (ms) | AWQ TTFT (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 10.83 ± 0.00 | 5.01 ± 0.00 | **2.16×** | 92 | 198 | 24 | 22 |
| 4 | 10.93 ± 0.01 | 5.29 ± 0.02 | **2.07×** | 363 | 739 | 54 | 53 |
| 16 | 11.67 ± 0.02 | 6.19 ± 0.01 | **1.89×** | 1,339 | 2,453 | 147 | 165 |
| 64 | 16.67 ± 0.03 | 11.84 ± 0.10 | **1.41×** | 3,712 | 5,067 | 306 | 402 |
| 128 | 20.91 ± 0.05 | 19.24 ± 0.05 | **1.09×** | 5,886 | 6,322 | 429 | 503 |

KV cache 容量（启动日志 + `/metrics`）：

| 显存比例 | 相当于 | BF16 | AWQ W4 | 比值 |
|---|---|---|---|---|
| 0.90（72 GB） | A100-80GB | 447,280 token（27,955 block） | 525,824 token（32,864 block） | 1.18× |
| 0.30（24 GB） | 24 GB 消费级卡 | 64,224 token（4,014 block） | 142,832 token（8,927 block） | **2.22×** |

三次重复之间的标准差都小于 1%，所有轮次的抢占次数都为 0。启动日志显示 AWQ 走的是 `MarlinLinearKernel`。

![TPOT 与吞吐](../stage1/figures/tpot_throughput_vs_concurrency.png)
![加速比](../stage1/figures/speedup_vs_concurrency.png)

### 用"字节模型"解释这些数字

把 batch=1 的 TPOT 写成两部分：

```
TPOT = 固定开销 c  +  每步读取字节数 / 有效带宽 B_eff
```

BF16 读 15.01 GB、实测 10.83 ms；AWQ 读 4.68 GB、实测 5.01 ms。两个方程两个未知数：

```
10.83 = c + 15.01 / B_eff
 5.01 = c +  4.68 / B_eff      →   B_eff ≈ 1.78 TB/s（峰值 2.04 的 87%），c ≈ 2.4 ms
```

这说明了三件事：

1. **为什么加速比只有 2.16× 而不是字节比 3.2×**：每步约 2.4 ms 的固定开销（attention 读 KV、采样、调度、kernel 启动等）不随权重量化而缩短。权重越小，这部分占比越大。
2. **对第 4 阶段的预测**：如果 vLLM 里的 QTIP kernel 也能跑到同样的有效带宽，QTIP 2-bit 的 TPOT ≈ 2.4 + 2.80/1.78 ≈ **3.97 ms**（相对 BF16 约 2.7×），QTIP 4-bit ≈ 4.95 ms，和 AWQ 几乎一样。所以 H2 能带来的提升主要出现在 2–3 bit，而且上限被固定开销和 lm_head 卡住了。这是一个可以写进报告的**可检验预测**：第 4 阶段实测值偏离这个预测多少，正好衡量 QTIP 解码的额外代价。
3. **加速比随并发下降**（2.16× → 1.09×）：并发升高后，每步要处理的 token 变多，权重读取被更多 token 分摊，矩阵乘法逐渐转为受算力限制。此时 4-bit 省下的字节不再决定时间，而 Marlin 的反量化反而是额外计算。c=128 时 AWQ 只剩 9% 的优势。这是 H3 所说机制在 AWQ 身上的体现；H3 的核心问题是 **QTIP 的这条曲线会不会更早跌到 1 以下**。

**TTFT 的反常**：c≥16 时 AWQ 的 TTFT 反而比 BF16 高（165 vs 147 ms；402 vs 306 ms）。prefill 是矩阵乘矩阵、受算力限制，4-bit 权重要先反量化，所以 prefill 更慢。这也是一个支持 H3 机制的小证据：**一旦受算力限制，反量化开销就会显现**。

### 汇报时的说法

> 在当前设置下（A100-80GB，vLLM 0.32，输入 128 / 输出 512），社区 AWQ W4 在并发 1 时 decode 快 2.16 倍，到并发 128 时只快 1.09 倍；在 24 GB 的显存预算下，KV cache 容量是 BF16 的 2.2 倍。加速比随并发下降的趋势与 H2/H3 的预期方向一致，QTIP 会在第 4 阶段加入同一张图。

## 5.6 怎么读这些图

1. **C=1 时 4-bit 比 BF16 快多少？和字节数之比 3.2 倍差多远？** 实测比值通常小于理论值，因为 TPOT 里还有与字节数无关的固定开销（调度、采样、kernel 启动、attention），这部分不会因为量化而缩短。
2. **加速比随 C 怎么变？** 如果加速比随 C 增大而下降，就支持"带宽优势随 batch 增大而消失"（H2/H3 的方向）。
3. **吞吐曲线是否趋于平坦？** 平坦说明已经到达算力或调度上限。
4. **（第 2 阶段补上 GPTQ 后）AWQ 和 GPTQ 是否几乎重合？** 两者在 vLLM 里都走 Marlin kernel，存储格式几乎一样，速度本应接近。这个结果可以佐证大纲的观点："速度是系统属性（kernel），质量是算法属性"。

措辞仍然是"在当前设置下观察到"：这只是一张卡、一种负载、一个 vLLM 版本的结果。

## 自测题

1. 为什么 TPOT 不包括第一个 token？
2. 不加 `--ignore-eos`，AWQ 的吞吐可能比 BF16 "虚高"或"虚低"，为什么？
3. max-concurrency=128、输入 128 + 输出 512，KV cache 最多需要多少 token？A100-80GB 0.9 比例下够不够？（答：128 × 640 ≈ 8.2 万 token，约 10 GB；实测 BF16 有 44.7 万 token 的 KV 容量，够）
4. 如果要测"prefill 为主"的负载，应该改哪两个参数？
