# 第 4 章 Perplexity：复现 QTIP，并在 vLLM 里搭第一层质量对比

## 4.1 定义

语言模型对一段 token 序列 x₁…x_T 的 perplexity：

```
PPL = exp( −(1/N) · Σ_t log p(x_t | x_<t) )
```

即平均每个 token 负对数似然（NLL，也就是交叉熵损失）取指数。直观理解：PPL=6.5 表示模型在每个位置上平均"犹豫"于约 6.5 个等可能的选项。量化误差会让模型的预测分布偏离原模型，PPL 随之上升。

**计算方式**：把整段真实文本一次性喂给模型，每个位置都用"真实的前文"预测下一个 token，不需要模型自己生成。所以一次前向就能得到所有位置的 log 概率。

> **这和 teacher forcing 是什么关系？** teacher forcing 这个名字确实来自训练：训练时每一步都喂真实的前文，而不是模型自己上一步的输出，这样一次前向就能同时算出所有位置的损失。算 perplexity 用的是**同一种喂数据的方式**，区别在于**只做前向、不算梯度、不更新权重**，模型完全不变。有些资料也把这种做法叫 teacher forcing，但说成“对真实文本做一次前向、读出每个真实 token 的概率”更不容易误解。
>
> 反过来，如果让模型自己生成、再用生成的内容接着预测，那是在评估生成质量（比如 GSM8K 那种要模型写出答案的任务），不是 perplexity。

## 4.2 决定 PPL 数值的所有细节（复现最容易翻车的地方）

同一个模型，PPL 可以从 6.2 变到 8 以上，取决于下面这些设置。**论文数字只有在这些设置全部一致时才可比**：

| 设置 | 本项目（= QTIP 论文 Table 8） | 为什么重要 |
|---|---|---|
| 数据集与切分 | Wikitext-2-raw-v1 **test**；C4 validation 前 1100 篇 | train/test 不同，数字完全不同 |
| 拼接方式 | wikitext2 用 `"\n\n".join(texts)`，C4 用 `" ".join` | 影响 token 序列 |
| tokenizer | Llama-3.1 官方 tokenizer（第 3 章验证过） | 不同 tokenizer 的 token 数不同，每 token NLL 也不同 |
| BOS | 整段文本只在最前面有一个 BOS | 每个窗口都加 BOS 会让 PPL 略降 |
| 上下文长度 | **8192** | 上下文越长，前文越多，PPL 越低。同一个 BF16 模型在 2048 下测出的 PPL 明显高于 8192 下的 6.50 |
| 窗口方式 | **不重叠**切成 8192 的窗口，丢掉尾部 | 滑窗（stride<ctx）会让 PPL 更低 |
| 平均方式 | 先算每个窗口的平均 NLL，再对窗口平均 | 窗口等长时与"全局平均"相同 |

所以**最稳妥的做法是直接用论文作者的官方脚本**，这也是第 1 阶段的要求："用 QTIP 官方 `eval_ppl.py`"。

## 4.3 官方 `eval/eval_ppl.py` 逐行解读

```python
model, model_str = model_from_hf_path(args.hf_path)   # QTIP 模型 -> 自定义 LlamaForCausalLM，含 QuantizedLinear
for dataset in ['wikitext2', 'c4']:
    input_tok = gptq_data_utils.get_test_tokens(dataset, seed=0, seqlen=args.seqlen, model=model_str)
    nsamples = input_tok.numel() // args.seqlen
    input_tok = input_tok[0, :(args.seqlen * nsamples)].view(nsamples, args.seqlen)   # 不重叠窗口
    for ii in range(nsamples):
        output = model(input_tok[ii].cuda().view(1, -1), use_cache=False)[0]          # logits [1, T, V]
        shift_logits = output[:, :-1, :]       # 位置 0..T-2 的预测
        shift_labels = input[:, 1:]            # 对应真实 token 1..T-1
        loss = CrossEntropyLoss()(shift_logits.view(-1, V), shift_labels.view(-1))   # 窗口平均 NLL
        acc_loss += loss.item()
    ppl = exp(acc_loss / nsamples)
```

- `get_test_tokens` 来自 GPTQ 原始仓库，学术界的量化论文几乎都用它，所以数字能互相比较。
- 窗口的第 0 个 token 没有前文，不参与计算，所以每个窗口贡献 T−1 个预测。
- 量化模型在 batch=8192 个 token 时，走的是"先用 `decode_compressed` 把 Ŵ 解码成 FP16 再做 GEMM"（第 1 章 1.6.4），而不是 batch=1 的 matvec kernel。数值上两者等价。

**我们只改了 config 里的 `_name_or_path`（第 3 章），没有改任何 Python 代码。** 运行方式：

```bash
cd $QTIP_REPO && python -m eval.eval_ppl --hf_path $M_QTIP2 --seqlen 8192
```

作业脚本 `stage1/sbatch/ppl_qtip_official.sbatch` 依次测 BF16、QTIP 4/3/2-bit，用正则从日志里解析 `wikitext2 perplexity: x`，存成 JSON。

## 4.4 在 vLLM 里算 perplexity：`prompt_logprobs` 技巧

第 2 阶段的要求是"统一评估管线"，第 3 阶段的完成标准是"vLLM 里的 QTIP perplexity 与官方一致"。所以需要一个**能在 vLLM 里算 PPL 的工具**，而且它必须先在 BF16 上通过一致性检查。中期就把它做出来，第 2、3 阶段可以直接复用。

vLLM 是推理引擎，没有"返回 loss"的接口。但 `SamplingParams(prompt_logprobs=k)` 会返回 **prompt 中每个位置上真实 token 的 log 概率**（外加 top-k 候选），这正好就是 PPL 需要的全部信息：

```python
sp = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1)
outs = llm.generate([TokensPrompt(prompt_token_ids=w) for w in windows], sp)
for w, o in zip(windows, outs):
    plp = o.prompt_logprobs                               # 长度 T 的列表，plp[0] = None
    nll = [-plp[t][w[t]].logprob for t in range(1, T)]    # 字典里一定包含真实 token
```

几个设计要点（见 `stage1/ppl_vllm.py`）：

1. **直接喂 token id**（`TokensPrompt`），而不是文本。这样 vLLM 不会再做一次 tokenization，也不会自动加 BOS，输入和官方脚本**逐 token 相同**。
2. 两个环境各自用 QTIP 的 `get_test_tokens` dump 一份 token（`stage1/dump_ppl_tokens.py`），比较两份的 sha256。相同就说明两边 tokenizer（不同的 transformers 版本）切出的 token 完全一致，排除了一个隐藏变量。
3. `enable_prefix_caching=False`：每个窗口都完整计算一遍。
4. `max_num_seqs=4`：prompt logprobs 要对每个位置、整个 128256 维词表做 log_softmax，一个 8192 的窗口就要 4 GB（fp32）。限制并行的序列数可以防止显存溢出。
5. vLLM 默认返回的是**原始 logits 的 log_softmax**（不受 temperature 等采样参数影响），正是我们要的。

**一致性检查（sanity check）**：BF16 经官方脚本（HF transformers 前向）和经 vLLM 前向测出的 PPL 应该几乎相同（差异来自不同的 attention kernel 和 bf16 舍入顺序，通常在 0.01 量级）。如果相差很大，说明管线有 bug，后面所有 vLLM 里的数字都不可信。

## 4.5 结果

> 本节数字由 `python stage1/analyze.py` 生成，原始 JSON 在 `stage1/results/ppl/`，汇总表在 `stage1/results/summary_ppl.md`，图在 `stage1/figures/ppl_vs_bits.png`。

### 实测结果（2026-11-16，A100-SXM4-80GB）

| 配置 | 实际 bpw | 文件 | Wikitext2（官方脚本） | Wikitext2（vLLM） | 论文 Table 8 | 与论文差 | C4（官方） | C4（vLLM） |
|---|---|---|---|---|---|---|---|---|
| BF16 | 16.00 | 16.07 GB | **6.4997** | **6.4987** | 6.50 | −0.000 | 8.0225 | 8.0222 |
| AWQ W4 g128（社区） | 4.16 | 5.74 GB | — | **6.8079** | — | — | — | 8.3520 |
| QTIP 4-bit | 4.01 | 5.61 GB | **6.6091** | — | 6.61 | −0.001 | 8.1280 | — |
| QTIP 3-bit | 3.01 | 4.73 GB | **6.8039** | — | 6.80 | +0.004 | 8.3145 | — |
| QTIP 2-bit | 2.01 | 3.86 GB | **7.8195** | — | 7.82 | −0.001 | 9.1991 | — |

![质量 vs bits](../stage1/figures/ppl_vs_bits.png)

**三个检查全部通过：**

1. **复现检查**：四个数字与论文的差最大只有 0.004，远小于大纲规定的 0.05 阈值。基座权重（unsloth 镜像）、tokenizer（git oid 验证）、评测设置三者都与论文一致。
2. **token 一致性**：两个环境（transformers 4.45.2 和 5.19.0）独立 dump 的 token，sha256 完全相同：wikitext2 为 `e2a5f614…`（289,077 个 token，35 个窗口），c4 为 `0f1604c1…`（2,097,152 个 token，256 个窗口）。
3. **管线一致性（sanity check）**：BF16 在 vLLM 中为 6.4987，在官方脚本中为 6.4997，差 0.001；C4 差 0.0003。所以 vLLM 管线测出的 PPL 可以和官方脚本的数字直接放在一张表里比较，而且分辨率约为 0.001。这为第 3 阶段第 4 级测试（vLLM 版 QTIP 与官方差 < 0.02）准备好了工具。

**一个初步观察（不是结论）**：社区 AWQ W4（4.16 bpw）的 6.808 几乎等于 QTIP 3-bit（3.01 bpw）的 6.804，比 QTIP 4-bit 高 0.20。相对 BF16 的退化：QTIP 4-bit +0.11，AWQ W4 +0.31。如果这一结果在第 2 阶段自己量化的 AWQ/GPTQ 上依然成立，就意味着即使在 4-bit，QTIP 也有可测量的优势，比 H1 预期的"4-bit 差距很小"更强。需要注意：社区模型的校准数据和超参数我们无法控制，AWQ 模型的激活 dtype 是 FP16 而不是 BF16，所以汇报时只能说"在当前设置下观察到"。

**一个工程发现**：hugging-quants 和 RedHatAI 发布的社区 GPTQ INT4 模型都使用 `desc_act=True`（动态激活排序），**vLLM 0.32 已经拒绝加载这种格式**（报 `GPTQ group activation ordering (desc_act=True) is no longer supported`）。所以中期只有 AWQ 一个 4-bit 标量基线。第 2 阶段自己量化 GPTQ 时必须用 `desc_act=False` 或静态排序。这也说明，"同样叫 GPTQ W4"的模型能不能被 serving 引擎加载，取决于格式细节。

## 4.6 怎么解读（汇报第 5 页可以直接用）

- **复现检查**：大纲规定，与论文差异超过约 0.05 就要查原因。可能的原因有 tokenizer、transformers 版本、GPU 类型带来的数值差异、数据集版本。
- **一致性检查**：BF16 官方 vs vLLM 的差异，决定了 vLLM 管线能分辨的最小质量差别。
- **4-bit 横向比较**：AWQ/GPTQ W4（约 4.16 bpw）与 QTIP 4-bit（4.00 bpw）的 PPL 差距应该很小，这是 H1 的前半句。
- **2–3 bit**：中期只有 QTIP 的 2/3-bit 数字。GPTQ W2/W3 要在第 2 阶段自己量化。可以预告"预期 GPTQ W2 会严重退化"，但**不能当成结论说**。
- 措辞："在当前设置下观察到……"

## 自测题

1. 为什么不能拿 ctx=2048 测出的数字和论文 Table 8（ctx=8192）比？
2. 如果每个窗口开头都加一个 BOS，PPL 会变高还是变低？为什么？
3. `prompt_logprobs=1` 返回的字典里可能有 2 个 token，为什么？（答：top-1 候选 + 真实 token，两者不同时就有 2 个）
4. 一致性检查发现 vLLM BF16 比官方高 0.3，你会按什么顺序排查？
