# 旧 QTIP-vLLM 集成代码问题清单

- 审查对象：`github.com/RunxinShao/vllm`，分支 `add-qtip-inference`（4 个 commit，最后提交于 2025-05-24，基于 2025-05-14 的 vLLM main）
- 涉及文件：`vllm/model_executor/layers/quantization/qtip.py`（144 行）、`vllm/_custom_ops.py`（+180 行）、2 个测试文件
- 对照基准：QTIP 官方仓库 `Cornell-RelaxML/qtip` @ `e90c668`（`lib/codebook/bitshift.py`、`lib/linear/quantized_linear.py`），以及 `relaxml/Llama-3.1-8b-Instruct-QTIP-{2,3,4}Bit` 的真实 config 和权重
- 快照：`review/old_branch_snapshot/`

**结论**：旧代码是一个框架草稿，目前**无法加载任何官方 QTIP checkpoint**。即使把加载问题全部修好，前向计算也缺少 Hadamard 变换、尺度错了 32 倍、不支持 V=2，因此输出必然是错的。现有测试只检查张量形状，用的是随机索引和随机码本，所以上述问题都能"通过测试"。这就是第 3 阶段必须**正确性优先**、先建参考实现再做四级测试的原因。

## P0：导致无法运行或结果错误

| # | 问题 | 位置 | 官方实现 / 事实 | 后果 |
|---|---|---|---|---|
| 1 | `process_weights_after_loading` 调用了 `self.cb.unpack_trellis(...)`，但 `_custom_ops.bitshift_codebook` **没有定义这个方法** | qtip.py:127 | 官方 `bitshift_codebook.unpack_trellis(packed, T)`：按 uint16 拆 bit → tail-biting 拼接 → 每步左移 K·V 位、补 K·V 个新 bit，得到 L=16 位状态 | 加载阶段直接 `AttributeError` |
| 2 | 量化配置从 `quantize_config.json` 读取平铺的 `td_x/L/K/...` | qtip.py `get_config_filenames / from_config` | 官方 checkpoint 没有这个文件，参数在 `config.json["quip_params"]` 里，也没有 `quant_method` 字段 | vLLM 根本识别不出这是 QTIP 模型 |
| 3 | 权重注册为 `qweight`，形状 `[in/64, out]`，int32 | qtip.py `create_weights` | checkpoint 中每层恰好 4 个张量（已读 safetensors 头部核实）：`trellis` I16 `[(out/16)·(in/16), 256·K/16]`（q_proj 2-bit 为 `[65536, 32]`）、`SU [in]`、`SV [out]`、`tlut [512, 2]`。注意 dtype 不统一：2/3-bit 的 SV、tlut 是 BF16，4-bit 的 SV 是 F32、tlut 是 F16。`rcp`、`tp_rank` 是官方代码中的 buffer，不在 checkpoint 里 | 名字和形状都对不上，权重加载失败 |
| 4 | `SU`、`SV` 用 `register_buffer` 注册，没有 `weight_loader` | qtip.py `create_weights` | vLLM 的 `load_weights` 遍历 `named_parameters()` 加载 | 即使名字对上，SU/SV 也不会被加载（或在加载时 KeyError） |
| 5 | 码本的可训练查找表 `tlut` 从未加载；`lut` 模式下用 `torch.randn` 随机初始化 | _custom_ops.py `bitshift_codebook.__init__` | 官方模型是 HYB 码（`decode_mode=quantlut_sym`，`tlut_bits=9`），每层有一张训练好的 `tlut [512, 2]` | `quantlut_sym` 分支 `assert tlut is not None` 直接失败；`lut` 分支则生成随机码本 |
| 6 | **完全没有随机 Hadamard 变换** | 全分支 `grep hadamard` 为空 | 前向 = `x·SU → H^T → /32 → @Ŵ^T → H → ·SV·32`；14336 维需要 H₂₈⊗H₅₁₂ | 输入没有旋转到量化所用的基上，输出完全错误 |
| 7 | 尺度错误：只在输出乘 `SV * scale(32)`，输入没有除以 32 | _custom_ops.py `bitshift_gemm` | 官方输入除 32、输出乘 32，两者抵消 | 输出放大 32 倍 |
| 8 | 不支持 V=2：`assert recons.shape[0] == 1` | _custom_ops.py `bitshift_gemm` | 所有官方预量化模型都是 V=2；`recons` 输出 `[V, B, T/V]`，需要交错重排成 `[B, T]` | 官方模型一律断言失败 |
| 9 | 矩阵方向和分块顺序错误：把 `m` 当作输入维度，按 `(row_blocks, col_blocks, td_x, td_y)` 还原后做 `x @ Ŵ^T` | _custom_ops.py `bitshift_gemm` | 官方 Ŵ 是 `[out, in]`，`reshape(out/16, in/16, 16, 16).transpose(1, 2)` | 方阵时形状碰巧正确但数值错位；非方阵直接报错 |
| 10 | 忽略 vLLM 的融合投影：`output_size_per_partition = sum(output_partition_sizes)`，当作一个矩阵处理 | qtip.py `create_weights` | vLLM 把 q/k/v 融合为 `qkv_proj`（4096+1024+1024），把 gate/up 融合为 `gate_up_proj`。QTIP 是逐个矩阵量化的，各有自己的 SU/SV/tlut 和对应尺寸的输出 Hadamard | 需要按分片分别计算后拼接，或在 vLLM 中取消融合 |
| 11 | 只声明支持 FP16 激活 | qtip.py `get_supported_act_dtypes` | Llama-3.1 默认 BF16；QTIP 内部计算用 FP16/FP32 | 需要明确选择 `--dtype float16` 或在层内做类型转换，并验证数值 |

## P1：性能与工程设计

| # | 问题 | 说明 |
|---|---|---|
| 12 | Python fallback 在**每次前向（包括每个 decode step）**都把整个矩阵解码一遍 | 比 BF16 慢几个数量级，无法用来测速度；只能当正确性参考 |
| 13 | `decode_3inst` 经由 `.cpu().numpy()` 做位转换 | 会触发 GPU 与 CPU 同步，无法被 CUDA graph 捕获 |
| 14 | `get_min_capability() = 60` | Python fallback 无所谓，但接入官方 kernel 后需要 sm80+（A100/H100/H200） |
| 15 | 基于 2025-05 的 vLLM V0 引擎（测试里 `VLLM_USE_V1=0`），并直接修改 vLLM 源码 | V0 已被移除，fork 很难 rebase。改为 out-of-tree 插件：`@register_quantization_config("qtip")`，绑定第 0 阶段锁定的 vLLM 版本 |
| 16 | 分支混入了与 QTIP 无关的 Dockerfile 改动 | 新插件仓库只保留 QTIP 相关代码 |

## P2：测试

| # | 问题 | 改进（即第 3 阶段的四级测试） |
|---|---|---|
| 17 | 测试只断言输出形状；索引用 `torch.randint`、码本用 `torch.randn`；只测 V=1 | 第 1 级：用**真实 checkpoint 的某一层**，解码出的 Ŵ 与官方 `get_hatW` 逐元素相等 |
| 18 | 从不与参考实现比较数值 | 第 2 级：随机输入 x，层输出与官方 `QuantizedLinear` 的相对误差 < 1e-3 |
| 19 | 端到端测试被注释掉 | 第 3 级：10 条 prompt 的 logits 接近，greedy 输出文本一致；第 4 级：vLLM 内 Wikitext2 perplexity 与官方差 < 0.02 |
| 20 | 配置测试用了 `V=2 + decode_mode=1mad`，这是非法组合（1MAD 要求 V=1），却能通过 | 配置类在 `from_config` 中校验参数组合 |

## 关于大纲中预先列出的疑点

- "`unpack_trellis` 没有按每权重 K bit、L-bit 窗口重叠解包"：在最终分支里这个函数**根本不存在**（见 #1），问题比预想的更早暴露。新实现按格式重写解码（见 docs/08；注意 `unpack_trellis` 不适用于发布的模型），并用第 1 级测试验证。
- "int32 上移位超过 32 位"：旧分支的 `decode_1mad/2mad/3inst` 已经转成 int64 并做了 `& (2^32-1)` 掩码，与官方一致，**这一条不成立**。新实现解包时状态只有 16 位，int32 足够，但 LCG 乘法 `x * 34038481` 必须在 int64（或 uint32 溢出语义）下计算。
- "缺少随机 Hadamard 变换"：**确认**（#6）。
- "测试只检查形状、用随机索引"：**确认**（#17–#19）。

## 第 3 阶段的修复顺序（由上表推出）

1. 写参考实现：直接 import 官方 `lib.codebook.bitshift`，给定真实 checkpoint 的一层，输出 Ŵ 和 y。
2. 插件骨架：`QTIPConfig.from_config` 读 `quip_params`；`create_weights` 按 checkpoint 的名字和形状注册 `trellis/SU/SV/tlut`（都作为带 `weight_loader` 的 parameter），按分片注册。
3. 按格式自己实现解码 + HYB 码本 + Hadamard，先做 eager 的"解码成 FP16 再 GEMM"。
   **更正（第 2 阶段）**：官方发布的模型在保存前按 CUDA kernel 的需要重排过，`unpack_trellis` 只适用于没重排的 trellis，直接用在发布模型上顺序是错的。官方推理实际走的是 `decode_compressed` / CUDA kernel。正确的格式见 docs/08。另外，QTIP 是 GPL v3，不能"移植"代码进 vLLM，只能按格式重写。
4. 逐级跑四级测试，全部通过后再接 CUDA kernel。
