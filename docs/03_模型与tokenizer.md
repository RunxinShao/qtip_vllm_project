# 第 3 章 模型下载与 tokenizer 统一：可验证地拿到同一份权重

## 3.1 要下载哪些模型

| 配置名 | HF 仓库 | 用途 |
|---|---|---|
| `bf16` | `unsloth/Meta-Llama-3.1-8B-Instruct` | 基座（见 3.2 为什么不用 meta-llama 原仓库） |
| `qtip2/3/4` | `relaxml/Llama-3.1-8b-Instruct-QTIP-{2,3,4}Bit` | QTIP 作者发布的预量化模型（HYB 码，L=16，V=2） |
| `awq4` | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | 社区 AWQ W4 g128，**中期汇报临时使用**，第 2 阶段换成自己量化的版本 |
| `gptq4` | `hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4` | 社区 GPTQ W4 g128，同上 |

脚本：`scripts/download_models.sh`。核心命令是 `hf download <repo> --local-dir <dir>`，同时设置 `HF_HUB_ENABLE_HF_TRANSFER=1`，用多线程下载，速度快很多。

## 3.2 gated 模型的问题与解决

`meta-llama/Llama-3.1-8B-Instruct` 是 **gated** 仓库：需要在网页上同意许可、等待审批，再用 HF token 下载。集群上没有配置 token，审批也可能要等。项目不能被这件事卡住，所以：

**权重**：用 unsloth 的非 gated 镜像。但"镜像"可信吗？不能只凭名字相信，要**验证**。HF 的 API 会公开每个文件的大小（gated 仓库也是），LFS 文件还会公开 sha256：

```bash
curl -s https://huggingface.co/api/models/unsloth/Meta-Llama-3.1-8B-Instruct/tree/main
curl -s https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/main
```

比较结果：4 个 safetensors 分片的字节数**逐一相同**（4976698672 / 4999802720 / 4915916176 / 1168138808）。meta 仓库对未授权用户隐藏了 sha256，所以这里只能对比大小。约 16 GB 的 bf16 张量文件大小精确到字节一致，加上后面实测的 perplexity 与论文的 BF16 数字吻合，足以确认是同一份权重。拿到 meta 授权后，可以再对比一次 sha256 作为最终确认。

**tokenizer**：这一项更关键。perplexity 对 tokenization 非常敏感：同一段文本，切法不同，token 数就不同，平均损失也会不同。unsloth 的 `tokenizer.json` 大小（17.2 MB）与官方（9.1 MB）不一样，而且它还多了一个改过 pad token 的 `special_tokens_map.json`。

解决办法：QTIP 作者的 2-bit 仓库里附带了一份 `tokenizer.json`，它的 **git blob oid**（`5cc5f00a5b203e90a27a3bd60d1ec393b07971e8`）与 meta 官方仓库中 `tokenizer.json` 的 oid **完全相同**。git oid 是对文件内容的 SHA-1 哈希，oid 相同就说明内容逐字节相同。所以这份就是官方 tokenizer。

> **git blob oid 怎么算？** `sha1("blob " + 文件字节数 + "\0" + 文件内容)`。HF 对非 LFS 小文件显示的 `oid` 就是它。`scripts/prepare_models.py` 里的 `git_blob_oid()` 在本地重新计算一遍并断言相等，下载被篡改或者损坏都会被发现。

## 3.3 让 QTIP 官方脚本不访问 gated 仓库

QTIP 的 `lib/utils/unsafe_import.py` 是这样拿 tokenizer 的：

```python
model_str = transformers.LlamaConfig.from_pretrained(path)._name_or_path   # = "meta-llama/Meta-Llama-3.1-8B-Instruct"
...
tokenizer = AutoTokenizer.from_pretrained(model_str)                        # gated -> 报错
```

`scripts/prepare_models.py` 做了三件事：

1. 把官方 tokenizer 放到独立目录 `$MODELS/llama31-official-tokenizer/`；
2. 把三个 QTIP 模型 `config.json` 的 `_name_or_path` 改成这个目录（原文件备份为 `config.orig.json`），**官方 Python 代码一行不改**；
3. 把基座目录里 unsloth 的 tokenizer 替换成官方版本，并删掉 `special_tokens_map.json`。

这样，BF16、QTIP、vLLM 三条路径用的都是**同一个** tokenizer。所有 vLLM 命令也都显式传了 `--tokenizer $TOKENIZER_DIR`。

## 3.4 认识 QTIP checkpoint 的内容

下载完后，可以直接读 safetensors 的头部（不需要加载权重），看每个张量的名字、形状和类型：

```python
import json, struct
f = open("$M_QTIP2/model.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]                 # 前 8 字节：头部长度
header = json.loads(f.read(n))
for k, v in header.items():
    if "layers.0." in k: print(k, v["dtype"], v["shape"])
```

本项目实际读到的结果见第 6 章 6.2 节。这些名字和形状就是第 3 阶段 vLLM 插件的 `create_weights` 必须照着注册的内容，也是旧代码问题清单 #3 的直接证据。

## 3.5 模型大小与实际 bpw

`prepare_models.py` 最后会打印每个模型目录的字节数（`du -sb`）。用它可以反推线性层的实际 bpw：

```
线性层字节 ≈ 文件总字节 − embedding(1.05 GB) − lm_head(1.05 GB) − norm 等(可忽略)
bpw ≈ 线性层字节 × 8 / 6.98e9
```

结果写在第 4 章的主表里，这是报告"bits per weight"一列的来源。名义上都叫 4-bit，W4 g128 实际约 4.16，QTIP 4-bit 实际约 4.0，这个差别要在表里如实反映。

## 自测题

1. 为什么只对比 4 个分片的文件大小还不足以 100% 证明权重相同？还缺什么证据？本项目用了什么间接证据？
2. 如果 BF16 用 unsloth 的 tokenizer、QTIP 用官方 tokenizer，最坏会出什么问题？
3. 为什么改的是 config.json 的 `_name_or_path`，而不是 QTIP 的 Python 代码？
