# 第 8 章 QTIP 的存储格式：从比特流到一个矩阵乘

第 1 章讲了 QTIP 为什么好，第 6 章用旧代码的错误反推了它的格式。这一章把格式**完整、准确**地写下来：读完以后，你应该能不看任何现成代码，只凭这一章写出一个解码器，并且和官方逐位一致。我们自己就是这样做的，成品在 `stage2/qtip_reference.py`（约 100 行纯 PyTorch），第 1、2 级测试证明它和官方完全一致。

> **为什么要"不看代码重写"？** QTIP 官方仓库是 GPL v3 许可证，vLLM 是 Apache 2.0。把 GPL 代码复制进 vLLM，PR 不可能被合并。算法和数据格式本身不受版权保护，所以正确的做法是读懂格式，再自己实现（clean-room）。vLLM 的 QTIP issue（#11416）里也有人指出了这一点。

---

## 8.1 一层存了什么

Llama-3.1-8B 第 0 层 q_proj（4096×4096）的四个张量，直接读 safetensors 头部得到（`stage2/` 里的命令，见第 9 章）：

| 张量 | 形状 | dtype（2/3-bit） | dtype（4-bit） | 含义 |
|---|---|---|---|---|
| `trellis` | `[(4096/16)·(4096/16), 16K] = [65536, 16K]` | int16 | int16 | 每个 16×16 小块（tile）一行，存这个 tile 的比特流 |
| `SU` | `[4096]`（= 输入维） | bf16 | bf16 | 输入端的符号/尺度 |
| `SV` | `[4096]`（= 输出维） | bf16 | **fp32** | 输出端的符号/尺度 |
| `tlut` | `[512, 2]` | bf16 | **fp16** | HYB 码本（可训练的查找表） |

- K 是每个权重的 bit 数。一个 tile 有 256 个权重，所以要 256·K bit = 16K 个 16 位字：2-bit 32 个，3-bit 48 个，4-bit 64 个。
- 整个模型每层 7 个矩阵 × 4 个张量 = 28 个，加上 2 个 layernorm，32 层共 960 个，再加 embedding、norm、lm_head，正好是 checkpoint 里的 963 个张量。**没有任何别的东西**：旧代码以为的 `rcp`、`tp_rank` 只是官方代码里的运行时变量。
- `config.json` 里没有标准的 `quantization_config`，参数放在 `quip_params` 里：`K, L=16, V=2, td_x=td_y=16, tlut_bits=9, decode_mode="quantlut_sym"`。

## 8.2 一层的前向计算

设输入 x（每行一个 token，k 维），输出 y（m 维），一层的计算是：

```
1. a = x * SU                  逐元素，SU 长 k
2. a = H_kᵀ(a) / 32            k 维正交 Hadamard 变换
3. Ŵ = decode(trellis, tlut)   [m, k]，下面 8.3–8.6 节
4. b = a @ Ŵᵀ                  普通矩阵乘
5. b = H_m(b)                  m 维正交 Hadamard 变换
6. y = b * SV * 32             逐元素，SV 长 m
```

- `/32` 和 `*32` 互相抵消，作用只是让第 4 步的 fp16 中间结果不溢出。实现时可以直接把它们折进 SU、SV：`SU/32`、`SV*32`，少两次乘法，结果完全一样。
- 官方在第 2 步用 fp32 做变换，第 4 步用 fp16 的 Ŵ 和 fp16 的激活做矩阵乘，输出转回模型的 dtype（bf16）。

## 8.3 Hadamard 变换：最容易出错的地方

"正交 Hadamard 变换"就是乘一个元素为 ±1/√n 的正交矩阵 H。n 是 2 的幂时，用 Sylvester 构造（`H_2n = [[H_n, H_n], [H_n, -H_n]]`），可以用 O(n log n) 的蝴蝶算法计算，叫 FWHT。

Llama 的 14336 不是 2 的幂。QTIP 的做法是 **n = K · 2^p**：

```
把 a 看成 [K, 2^p] 的矩阵
对每一行做 2^p 维的 FWHT            （蝴蝶算法）
再用一个 K×K 的 Hadamard 矩阵乘在左边，混合这 K 行
整体除以 √n
```

14336 = 28 × 512，所以要一个 **28×28 的 Hadamard 矩阵**。问题来了：**28 阶 Hadamard 矩阵不止一个。** 权重是用某一个特定矩阵旋转过的，推理时必须用同一个，否则输出全错。

我们踩了两个坑，都是第 2 级测试抓出来的：

1. vLLM 依赖的 compressed-tensors 库自带一个已知 Hadamard 矩阵文件。它的查找函数 `_fetch_hadamard_divisor(n)` 会挑**最大的**可用因子：对 14336 它选了 224（14336 = 224 × 64），而 QTIP 选 28。分解不同，结果就不同。
2. 改成按 QTIP 的规则选因子以后，逐个比对 QTIP 用到的 12 种阶数：其中 10 种和 compressed-tensors 的**完全相同**，**20 阶和 124 阶不同**（是另一种构造，不是转置或符号差异）。

QTIP 的选因子规则很简单：它的候选 K 都是"4 × 奇数"（12, 20, 28, …, 172），所以 K = 4 × (n 的奇数部分)。因此：

- Llama-3/3.1 全系（hidden 4096/8192/16384，MLP 14336/28672/53248）用 28 和 52，**支持**；
- Llama-2-7B（MLP 11008 = 43 × 256）用 172，**支持**；
- Llama-2-13B（hidden 5120 = 5 × 1024）要 20 阶，**不支持**，加载时报错。

## 8.4 一个 tile 的比特流：状态就是一个循环窗口

每个 16×16 tile 的 256 个权重，由 128 个 16 位"状态"各解码出 2 个（V=2）。把这个 tile 的 16K 个字按高位在前（MSB-first）连成一条 256K 位的比特流，那么：

```
状态 t（t = 0..127）= 比特流中从第 2K·t 位开始的 16 位，超出末尾就绕回开头（tail-biting）
```

用 2-bit 举例：状态 0 是第 0–15 位，状态 1 是第 4–19 位，状态 2 是第 8–23 位……相邻状态共享 12 位，每个状态只"新增" 4 位 = 2 个权重 × 2 bit。最后几个状态会绕回开头，所以不需要额外的起始位，**存储正好是每权重 K bit**。

> 第 6 章 6.6 节的练习用的是官方的 `unpack_trellis`，那个函数是给"没有重排过"的 trellis 用的。官方发布的模型都经过了 8.6 节的重排，`unpack_trellis` 直接用在它们身上，顺序是错的。官方推理时真正走的是 `decode_compressed`（batch>1）或 CUDA kernel（batch=1）。我们在第 1 级测试里确认了这一点，并更正了第 6 章和旧代码问题清单。

## 8.5 HYB 码本：哈希 + 512 项小表

每个 16 位状态 s 变成 2 个数（全部在 32 位无符号整数里算）：

```
h    = s · (s + 1)  mod 2^32        一次乘法做哈希
idx  = (h >> 6) & 511               取 9 位，索引 tlut 的 512 行
neg  = (h >> 15) & 1                再取 1 位
(w0, w1) = tlut[idx]
if neg: w0 = -w0                    只翻转第一个数的符号
```

这就是 `decode_mode = "quantlut_sym"`（论文里的 HYB）。tlut 只有 512×2 个 fp16（2 KB），能放进 GPU 的共享内存，这是它解码快的原因。

## 8.6 状态在 tile 里的位置，和发布格式的"重排"

**状态 t 解出的两个权重在 tile 里的位置**是：

```
行   = 8·(t % 2) + t // 16
列   = 8·(t // 2 % 2) + 2·(t // 4 % 4)，以及它右边一列
```

这个奇怪的顺序是 NVIDIA tensor core 指令 `mma.m16n8k16` 的 A 矩阵寄存器布局：官方 CUDA kernel 让每个线程解码出的值直接就落在它做矩阵乘需要的寄存器里，省掉一次重排。

**发布格式还额外"交错"了一次**：为了让官方 kernel 的读取对齐，相邻的 2×2 个 tile 的字节被交错存放。把它还原成"每个 tile 一条连续比特流"的公式（vLLM 里叫 `repack_trellis`，加载时做一次）：

```python
b = trellis.view(uint8).view(m//32, k//32, 32, 2, 2, K)     # [行对, 列对, 32, 列奇偶, 行奇偶, K 字节]
b = b.permute(0, 4, 1, 3, 2, 5).flip(-1)                    # 每 K 个字节倒序
b = b.reshape(m//16, k//16, 16*K, 2).flip(-1)               # 每 2 个字节交换 -> 大端 16 位字
```

这三行我们是从官方 `decode_compressed` 的索引变换推出来的，再用第 1 级测试验证：解码出的 Ŵ 和官方**逐位相等**。

## 8.7 官方仓库导读（只读推理需要的部分）

本地 clone：`foundation of GenAI/qtip_official`（commit e90c668）。

| 文件 | 作用 | 读法 |
|---|---|---|
| `lib/linear/quantized_linear.py` | 一层存哪些 buffer，前向转给 `BitshiftLinear` | 先读，10 分钟 |
| `lib/codebook/bitshift.py` → `BitshiftLinear.forward` | 8.2 节的 6 步，以及按 batch 选三条路径 | 重点 |
| `lib/codebook/bitshift.py` → `quantlut_sym` | 8.5 节的码本 | 对照公式读 |
| `lib/utils/kernel_decompress.py` | 8.4–8.6 节的全部解码（纯 PyTorch，55 行） | 最难也最重要 |
| `lib/utils/matmul_had.py` → `matmul_hadU_cuda`、`get_hadK` | 8.3 节 | 看 K 怎么选 |
| `lib/codebook/__init__.py` | CUDA kernel 按形状注册，只有 batch=1 | 知道有这回事即可 |
| `qtip-kernels/src/inference.cu` | batch=1 的融合 kernel | 选读，看它怎么用共享内存放码本 |
| `lib/algo/ldlq.py`、`lib/algo/finetune.py`、`quantize_llama/` | 量化过程（Viterbi、LDLQ、微调） | 我们不量化，选读 |

## 8.8 我们的参考实现，和第 1、2 级验证

`stage2/qtip_reference.py` 的函数和上面的章节一一对应：`repack`（8.6）、`states`（8.4）、`codebook`（8.5）、`state_positions` 和 `dequantize`（8.6）、`hadamard`（8.3）、`linear`（8.2）。

验证方法（`stage2/dump_official_layer.py` + `stage2/check_reference.py`）：在官方环境里，用官方 `QuantizedLinear` 对第 0 层的 7 个矩阵导出解码权重 Ŵ 和固定输入下的输出；再在 vLLM 环境里用参考实现重算、比较。

| | 第 1 级：Ŵ 逐位相等 | 第 2 级：输出相对误差（batch 16） | batch 1（对比官方融合 kernel） |
|---|---|---|---|
| 2/3/4-bit × 7 个矩阵 | **21/21 全部相等** | 0（2 的幂维度）～ 4.3e-4（14336 维） | 约 1e-3 |

batch 1 那一列约 1e-3 的误差，是官方自己两条路径之间的差别（融合 kernel 的输出不经过 fp16 舍入），不是我们的误差。

## 自测题

1. 一个 3-bit 的 tile 有多少个 16 位字？状态 5 从第几位开始？（48；第 30 位）
2. 为什么 tail-biting 能让存储正好是 K bit/权重？如果不绕回，要多存多少位？
3. 把 `/32` 折进 SU 以后，`SU` 应该乘还是除 32？`SV` 呢？
4. 维度 n = 11008，QTIP 用几阶的 Hadamard 因子？FWHT 的长度是多少？
5. 解释为什么"挑最大的可用因子"在数学上也是一个合法的 Hadamard 变换，却不能用于 QTIP 的权重。
6. 状态 t = 17 的两个权重在 tile 的哪一行、哪两列？
