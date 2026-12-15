# 第 9 章 把 QTIP 接进 vLLM：一步一步对照真实代码

这一章讲 `vllm-qtip` 仓库（vLLM v0.32.0 + 我们的分支 `qtip`）里的改动。读完以后你应该能回答 PR 评审时会被问到的每一个"为什么这样写"。所有改动一共 8 个文件（下表把两个测试文件、两个文档文件各合成一行；行数以提交 47ebd7b 为准）：

| 文件 | 行数 | 内容 |
|---|---|---|
| `vllm/model_executor/layers/quantization/qtip.py` | 新增 231 | 配置类、线性层方法、Hadamard、自定义算子 |
| `vllm/model_executor/layers/quantization/utils/qtip_utils.py` | 新增 158 | 重排函数和三个 Triton kernel |
| `vllm/model_executor/layers/quantization/__init__.py` | +3 | 注册方法名 `qtip` |
| `vllm/transformers_utils/config.py` | +5 / −1 | 识别官方 checkpoint 的 `quip_params` |
| `tests/kernels/quantization/test_qtip.py`、`tests/quantization/test_qtip.py` | 新增 53 + 39 | kernel 测试和端到端测试 |
| `docs/features/quantization/qtip.md`、`README.md` | 新增 29 / +2 | 用户文档和硬件支持表 |

> 前提：先读第 8 章。这一章只讲"vLLM 这一侧"。

---

## 9.1 vLLM 调用一个量化方法的完整流程

```
vllm serve relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit
│
├─ 读 config.json（transformers_utils/config.py: get_config）
│    官方 checkpoint 没有 quantization_config，只有 quip_params
│    ★ 我们加的 4 行：把 quip_params 包装成 {"quant_method": "qtip", ...}
│
├─ ModelConfig._verify_quantization：在 QUANTIZATION_METHODS 里找到 "qtip"
│    ★ __init__.py：把 "qtip" 加进列表，映射到 QTIPConfig
│
├─ QTIPConfig.from_config(dict)：检查是不是 HYB 格式，读出 K
│
├─ 建模型：每个 LinearBase（qkv_proj、o_proj、gate_up_proj、down_proj）
│    get_quant_method → QTIPLinearMethod
│    create_weights(layer, ..., output_partition_sizes=[4096,1024,1024], ...)
│
├─ 加载权重：AutoWeightsLoader 遍历 safetensors
│    "…q_proj.trellis" → 改名成 "…qkv_proj.trellis"，张量上挂 shard_id="q"
│    调用 param.weight_loader(param, tensor)   ← 我们的 _load_shard
│
├─ process_weights_after_loading(layer)：重排比特流、折叠常数、准备 Hadamard 因子
│
└─ 每次前向：apply(layer, x) 代替 F.linear(x, W)
     torch.compile 把它编译进整张图；decode 阶段再用 CUDA graph 重放
```

第 6 章 6.3 节画过这张图的简化版，当时旧代码在每一步都有问题。下面逐步看新代码怎么做。

## 9.2 识别官方 checkpoint（`transformers_utils/config.py`，+4 行）

```python
# QTIP checkpoints keep their parameters in "quip_params".
if quantization_config is None and "quip_params" in config_dict:
    quantization_config = {"quant_method": "qtip", **config_dict["quip_params"]}
```

**为什么放在这里？** vLLM 读取量化配置只有这一个入口。紧挨在上面的是 ModelOpt 旧格式的同类兼容代码（它从 `hf_quant_config.json` 读）。放在这里，后面的流程完全不用改，用户直接 `vllm serve relaxml/...` 就能用，不需要手动改 config 或加 `--quantization`。这个文件不属于 vLLM 的核心文件（见 AGENTS.md）。

## 9.3 `QTIPConfig`：只接受我们验证过的格式

```python
_HYB_PARAMS = {"L": 16, "V": 2, "tlut_bits": 9, "decode_mode": "quantlut_sym",
               "td_x": 16, "td_y": 16, "split_for_tp": False}
```

`from_config` 发现任何一项不符（或者 K 不在 2/3/4）就报错。**宁可拒绝，也不能"能加载但算错"**，这正是旧代码的教训（第 6 章 #20）。`split_for_tp=True` 的是 405B 的 TP8 模型，它的 Hadamard 是按 GPU 分块做的，我们没实现，所以明确拒绝。

同样的道理，带非空 `skip_list` 的配置也直接拒绝。Llama-3.1-70B（YAQA 版）和 Llama-3.3-70B 的 checkpoint 写着 `skip_list: ['0_v']`：第 0 层的 v_proj 没量化，存的是普通 fp16 `weight`，而且每个量化矩阵还多存一个 `tp_rank`。我们的方法要求融合层 `qkv_proj` 的三个分片都是 QTIP 格式，也没有 `tp_rank` 这个参数。不检查的话，加载到一半会报 `There is no module or parameter named ...tp_rank`，用户看不出是"格式不支持"。

`get_min_capability() = 80`：kernel 用到 bf16 和 Triton 的一些特性，只在 Ampere 及更新的卡上测过。`get_quant_method` 只给 `LinearBase` 返回 QTIP 方法；embedding 和 lm_head 返回 None，保持 16 位（和官方一致）。

## 9.4 `create_weights`：融合层的关键

vLLM 把 q、k、v 三个矩阵合成一个 `qkv_proj` 层，`output_partition_sizes=[4096, 1024, 1024]`；把 gate、up 合成 `gate_up_proj`，`[14336, 14336]`。但 QTIP 是**每个矩阵单独量化**的：各有自己的 SU、SV、tlut，输出端 Hadamard 也按各自的维度做。所以不能当成一个大矩阵处理（旧代码 #10）。

我们的做法：每种张量注册**一个**参数，把各个分片按顺序放在里面：

| 参数 | 形状（qkv_proj，2-bit） | 分片怎么放 |
|---|---|---|
| `trellis` | `[65536+16384+16384, 32]` | 沿第 0 维拼接（每个分片 m/16 · k/16 行） |
| `SU` | `[3, 4096]` | 第 s 行是第 s 个分片 |
| `SV` | `[4096+1024+1024]` | 沿第 0 维拼接 |
| `tlut` | `[3, 512, 2]` | 第 s 个是第 s 个分片 |

加载时 vLLM 会调用每个参数上挂的 `weight_loader`。v0.32 的约定是：分片编号**作为属性挂在张量上**（`loaded_weight.shard_id`，"q"/"k"/"v" 或 0/1），这是我们读了 `models/utils.py` 和 `layers/linear.py` 才确认的。`_load_shard` 根据它找到目标位置，并且**断言形状一致**，避免 copy_ 的广播悄悄"成功"。

dtype 的选择也有讲究：SU、SV、tlut 都按 fp32 注册。checkpoint 里是 bf16/fp16，加载成 fp32 是无损放宽，vLLM 不会报警告；如果直接注册成 fp16，每层都会打印一条 dtype 不匹配的警告（我们第一次跑时就刷了屏）。

## 9.5 `process_weights_after_loading`：加载后只做一次的事

1. **重排比特流**（`repack_trellis`，第 8 章 8.6 节）：变成每个 tile 一条连续的大端 uint16 流，kernel 读起来最简单。大小不变。
2. **折叠常数**：`SU /= 32`、`SV *= 32`（第 8 章 8.2 节）。
3. `tlut` 转成 fp16（和官方一致）。
4. **准备 Hadamard 因子**，注册成层上的 buffer：输入侧 `had_in`（k 维，转置），每个分片的输出侧 `had_out{s}`。维度是 2 的幂时为 None。注册成 buffer 而不是放在全局缓存里，是因为 torch.compile 能把 buffer 当作图的输入正常追踪；全局缓存的函数调用可能让编译中断（graph break），而 vLLM 要求整图编译。

## 9.6 `apply`：一次前向

```python
h = _hadamard((x * SU[:, None]).half(), had_in)        # 所有分片的输入变换一次做完 [S, M, k]
for 每个分片 s:
    y_s = qtip_gemm(h[s], words_s, tlut_s, m_s)          # 解码 + 矩阵乘（自定义算子）
    y_s = _hadamard(y_s, had_out_s) * SV_s
y = cat(y_s).to(x.dtype)
```

两个设计点：

- **只把"解码 + 矩阵乘"包成自定义算子**（`torch.ops.vllm.qtip_gemm`）。它内部要按 token 数选两条路径：≤4 个 token（`FUSED_MAX_TOKENS = 4`）走融合 kernel，更多走"先解码成 fp16 再用 cuBLAS"。这种按形状分支的逻辑必须藏在不透明的算子里，否则 torch.compile 会在动态的 batch 维上分支。其余的逐元素操作（乘 SU、转 fp16、乘 SV、拼接、转 bf16）留在外面，让 torch.compile 自动融合成少数几个 kernel。
- **Hadamard 用 vLLM 已有的 `hadacore_transform`**（csrc 里的 CUDA kernel，Sylvester 顺序，已归一化）。它只支持 fp16/bf16，所以我们在 fp16 里做变换，而官方在 fp32 里做。这带来约 1.6e-3 的层输出相对误差（官方自己两条路径之间的差异就有约 1e-3），PPL 上看不出差别（9.8 节）。

## 9.7 Triton kernel（`qtip_utils.py`）

三个 kernel 共用一个解码函数 `_decode`：给定一批 tile，读比特流、算状态、查码本，输出每个状态的两个 fp16 值。

- `_gemv_kernel`：≤4 个 token（`FUSED_MAX_TOKENS`）。每个程序负责 RT 个 tile 行（16·RT 个输出），沿输入维每次走 TJ 个 tile；乘积先在每个线程本地累加，**循环结束后只做一次归约**；输入维切成几段并行（split-K），最后 `atomic_add` 到 fp32 输出。
- `_dequantize_kernel`：>4 个 token 时，把整个矩阵解码成 fp16，再交给 cuBLAS。
- `repack_trellis`：纯 PyTorch，只在加载时运行。

**这个 kernel 是怎么一步步变快的**（2-bit，4096×4096，batch 1，A100-PCIe；同卡上官方 CUDA kernel 是 12.6 µs，BF16 cuBLAS 是约 19 µs）：

| 版本 | 时间 | 关键改动 | 教训 |
|---|---|---|---|
| v1：每个 tile 单独解码 | 42 µs | 直接照格式写 | 能跑，但比 BF16 还慢 |
| v2：`tl.gather` 取字 + `tl.dot` | 92 µs | 想用 tensor core | 寄存器↔共享内存的布局转换比省下的还多 |
| v3：块状解码，全局内存查码本 | 33 µs | 一次处理多个 tile | 2-bit 和 4-bit 一样快 → **瓶颈是解码计算，不是带宽** |
| v4：+ 本地累加 | 25 µs | 循环里不再做跨线程归约 | |
| v5：+ 码本放共享内存 | 22 µs | `tl.gather` 查 512 项表 | 随机查表放在 L1 里会冲突 |
| **v6：+ 相邻两行共用一次读取，uint16 比特流** | **17.6 µs** | 状态 t 和 t+1 在同一个 32 位窗口里 | 和官方差 1.4 倍，1024×4096 上追平官方 |

这张表本身就是一个结论：**在 A100 这种高带宽卡上，QTIP 的瓶颈是"解码每个权重要花多少条指令"**。官方手写 CUDA 也只做到 333 GB/s（2-bit），远低于 1.9 TB/s 的显存带宽。第 10 章会用端到端数据展开这一点。

## 9.8 测试：我们怎么知道它是对的

| 级别 | 内容 | 结果 | 怎么跑 |
|---|---|---|---|
| 1 | 解码出的 Ŵ 和官方逐位相等 | 21/21 | `stage2/sbatch/dump_ref.sbatch` + `check_ref.sbatch` |
| 2 | 层输出和官方比 | ≤4.3e-4（参考实现），≈1.6e-3（vLLM 内） | 同上；vLLM 内：`debug_layer.sbatch` |
| kernel | Triton 解码与纯 PyTorch 解码逐位相等；融合 GEMV 1/3 token 与参考相符 | 6/6 通过（A100、L40S） | `tests/kernels/quantization/test_qtip.py` |
| 配置 | 不支持的配置（K=5、td_x=8、split_for_tp、skip_list）在解析时就报错 | 4/4 通过 | `tests/quantization/test_qtip.py` |
| 3 | 端到端生成（1 个请求走融合 kernel，16 个走解码+cuBLAS） | 通过（A100、L40S） | `tests/quantization/test_qtip.py` |
| 4 | Wikitext2 / C4 perplexity 和官方差 < 0.02 | 最大差 0.0025 | `stage2/sbatch/ppl_qtip_vllm.sbatch` |
| lint | pre-commit（ruff、mypy、typos、SPDX、测试登记进 CI 等） | 全部通过 | `pre-commit run --files ...` |
| 回归 | vLLM 自带的、覆盖我们改动路径的测试（见下） | 分支和原版 v0.32.0 完全相同：639 过 / 5 跳过 / 8 失败（8 个都要访问受限的 meta-llama 仓库） | `stage2/sbatch/regression.sbatch`（`MODE=dev` / `MODE=base`） |

回归测试选的是 vLLM 自带测试里会经过我们改动的那些：

| 测试 | 为什么选它 |
|---|---|
| `tests/quantization/test_register_quantization_config.py` | 量化方法注册表（我们往里加了 `qtip`） |
| `tests/quantization/test_quantization_config_args.py`、`test_config_utils.py` | 量化配置的解析和校验 |
| `tests/config/test_model_arch_config.py`、`tests/test_config.py` | 模型配置加载（我们改了 `get_config`） |
| `tests/test_quantization_revision_pin.py` | 量化模型的版本固定逻辑 |
| `tests/transformers_utils/` | `transformers_utils/config.py` 所在的整个目录 |
| `tests/kernels/quantization/test_hadacore.py` | 我们复用的 Hadamard kernel |

同一批测试在分支和**没改过的** v0.32.0 上各跑一遍，失败列表逐条比较完全一致，所以这 8 个失败是环境原因（集群上的 HuggingFace 账号没有 Llama 受限仓库的权限），不是我们引入的。

| PPL | Wikitext2 vLLM | 官方 | C4 vLLM | 官方 |
|---|---|---|---|---|
| 2-bit | 7.8192 | 7.8195 | 9.1987 | 9.1991 |
| 3-bit | 6.8035 | 6.8039 | 8.3138 | 8.3145 |
| 4-bit | 6.6066 | 6.6091 | 8.1279 | 8.1280 |

## 9.9 开发环境：不编译 vLLM 也能改 vLLM

vLLM 完整编译要一个多小时。我们只改 Python 和 Triton（Triton 运行时才编译），所以用"预编译产物 + 源码"的方式，等价于官方推荐的 `VLLM_USE_PRECOMPILED=1`：

```bash
# 1. 把已安装的同一 commit 的 vLLM 复制一份（含编译好的 .so）
sbatch -p short -c 4 --mem=8G -t 2:00:00 stage2/setup_dev_tree.sh   # -> $WORK/vllm-dev
# 2. 把分支上改过的文件和 tests/ 覆盖过去（在笔记本 vllm-qtip/ 目录下）
COPYFILE_DISABLE=1 tar czf - $(git diff --name-only v0.32.0) tests pyproject.toml \
  | ssh explorer 'cd /scratch/$USER/qtip_vllm/vllm-dev && tar xzf -'
# 3. 运行时让 Python 先找到这份副本
PYTHONPATH=$WORK/vllm-dev python ...
```

踩过的坑：集群的网络文件系统上 `git checkout` 上万个小文件非常慢（两次超时）；macOS 自带的 openrsync 不支持 `--files-from`；flashinfer 采样器要现场编译，节点上的 nvcc 太旧，换新的又超出驱动版本，最后统一关掉 flashinfer 采样器（`VLLM_USE_FLASHINFER_SAMPLER=0`，所有配置同样设置，对比公平）。

## 9.10 离"能合进主仓库"还差什么

vLLM 的 AGENTS.md 对 AI 辅助的 PR 有硬性要求，提交前必须做到：

1. **你本人能解释每一行**（这一章和第 8 章就是为此写的），并且亲自跑过测试。
2. PR 描述里写清楚：为什么不是重复工作（已查过：没有开着的 QTIP PR，#11416 已因长期无人跟进关闭）、跑了哪些测试和结果、模型评测结果（9.8 节的 PPL 表）、**明确声明使用了 AI 辅助**。
3. 运行仓库里的 `pr-checklist` skill，处理它的发现。
4. 提交信息带 `Signed-off-by`（DCO）。

另外几点评审很可能会问，我们的回答：

- **为什么不直接用官方 CUDA kernel？** GPL v3，不能复制。Triton 版本是按格式重写的。
- **为什么不支持 TP？** QTIP 的 Hadamard 作用在整个输入/输出维上，按 TP 切分后每块要重新定义变换；官方也只为 405B 单独做了 TP8 版本的模型。可以作为后续 PR。
- **为什么 20/124 阶不支持？** 见第 8 章 8.3 节；要支持得把那两个矩阵的数据加进来。
- **只能跑 Llama-3.1-8B 吗？** 代码不针对某个模型：任何用 `LinearBase` 的模型都会走 `QTIPLinearMethod`，形状都从 config.json 推出来（9.4 节）。能不能跑取决于有没有 checkpoint、维数是否满足条件。relaxml 发布的 30 个模型逐个核对：

  | checkpoint | 维数（hidden / intermediate） | 状态 |
  |---|---|---|
  | Llama-3.1-8B-Instruct 2/3/4-bit | 4096 / 14336（因子 28） | 已验证 |
  | Llama-2-7B、7B-chat | 4096 / 11008（因子 172） | 应该能跑，未测 |
  | Llama-2-70B、70B-chat | 8192 / 28672（因子 28） | 应该能跑，未测 |
  | Llama-3.1-405B-Instruct | 16384 / 53248（因子 52） | 只有 2-bit（约 110 GB）放得进单卡；3/4-bit 要 TP，不支持 |
  | Llama-2-13B、13B-chat | 5120（因子 20） | 明确报错（20 阶矩阵和 QTIP 的不同） |
  | Llama-3.1-70B-Instruct（YAQA）、Llama-3.3-70B-Instruct | 有 `skip_list` 和 `tp_rank` | 明确报错（9.3 节）；支持它们需要"融合层里混用 QTIP 和 fp16 分片"，适合单独一个 PR |

  其他架构（Qwen、Mistral 等）没有官方 QTIP checkpoint。MoE 的专家层是 `FusedMoE`，不是 `LinearBase`，需要另写；有"不该量化的线性层"的模型（MoE 路由、视觉塔）也需要先加跳过机制。
- **vLLM 里不是已经有 Hadamard 变换了吗（QuIP / SpinQuant 那套）？** 有，而且我们复用了它的两块底层：同一个 `ops.hadacore_transform` kernel，以及 compressed-tensors 的那组非 2 的幂 Hadamard 矩阵。没复用的是上层的 `HadamardTransform` 模块（`compressed_tensors/transform/module.py`），原因有两个：它只读 compressed-tensors 的 `transform_config`，QTIP 的 checkpoint 没有这个配置；遇到维数不是 2 的幂时，它直接乘一个稠密的 n×n 矩阵（down_proj 是 14336×14336，每个 token 约 2 亿次乘加），而我们拆成"2 的幂部分用快速变换 + 一个 28×28 小矩阵"。
- **复杂度**：主代码约 390 行，超过 pr-checklist 里"高复杂度"的 250 行线，PR 描述里要说明理由：新增的是一个自包含的量化格式，不改任何核心文件。

## 自测题

1. 如果把 `SU` 注册成 `register_buffer` 而不是 Parameter，加载时会发生什么？（提示：第 6 章 #4）
2. 为什么 `_load_shard` 里要断言形状相等？举一个没有断言时会"静默出错"的例子。
3. `qtip_gemm` 的 fake 实现是干什么用的？删掉它，`vllm serve` 会在哪一步出错？
4. 为什么输入侧 Hadamard 可以三个分片一起做，输出侧不行？
5. 第 9.7 节 v3 的现象"2-bit 和 4-bit 一样快"说明了什么？如果瓶颈是带宽，应该看到什么？
