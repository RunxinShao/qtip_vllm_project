# 需要讨论的问题（QTIP × vLLM 期末）

> 本文件记录在完善期末材料时遇到的、需要你或队友决定的事情。每条写清楚：问题是什么、我目前怎么处理的、需要谁拍板。
> 所有新增内容都在 `final/` 目录里，12/15 已推送到 main（提交 de69388、012802f）。
>
> **12/15 更新（已对照 Canvas 上 CS6180 的公告和大纲）：**
>
> - **期末形式已确定**：12/16 11am–1pm 海报展，地点 SV 校区 Room 1045，和 CS7980 一起。然后是 12/18 交书面报告，代码按仓库评分。幻灯片只用于 11/18 的进度汇报，期末不需要。
> - **评分标准**（满分 100）：进度汇报 10；海报 50（问题 10、方法 10、结果和基线对比 15、分析 10、版面 5）；书面报告 20（问题和方法 5、实验和结果 10、局限和相关工作 5）；代码 20（真实代码 8、README 写清安装 + 一条命令出主要结果 + 数据来源 7、从报告数字能找到文件 5）。
> - **打印用的海报已经交了**：团队 12/11 上传了 `Poster 21 QTIP vLLM - v2.pdf`（36×24 英寸，编号 #21 = 报名表第 9 组 + 12），符合要求，由课程打印。`final/poster/` 里 48×36 的版本不会被打印，只能当加长版或者电子版用。
> - **队友的正式名字是 Xiaoyao Xu**（Canvas 名单、报名表、打印的海报都是这样），不是 Xiaoyao Yu。报告、海报、幻灯片里已经改正，作者顺序和打印的海报一致：Runxin Shao · Yanzhe Xi · Xiaoyao Xu。
> - **课程官方名称是 "Foundations for Generative AI"**，已经改正（打印的海报上写的是 "of"，没法改了）。
> - **课程没有关于 AI 工具使用的规定**（大纲和公告里都没有）。是否在致谢里写一句由你们决定。
> - **报告没有页数和模板要求**，只按上面的评分标准打分。现在的报告已经有相关工作、局限和复现附录。
> - **根目录 README 最上面改成了英文**，写了安装、主要结果的那一条命令和数据来源，因为代码评分看 README，助教 Yash 可能不读中文。下面的中文部分没动。
> - **还需要三个人决定的只有：**① 报告的 Contributions 段；② 12/16 现场谁讲哪部分。讲稿 `final/poster/pitch_script.md` 是按 48×36 版本写的，需要按打印的 #21 调整。③ 记得填 RSVP 表（订餐用，邀请的人也要填）。
>
> 所有图表和文字里的数字都来自仓库里已有的测量结果（`stage1/results`、`stage2/results`），或来自 `final/analysis/` 里能复现的计算。我没有编造任何实验数据。

## 这次做了什么（一览）

| 产出 | 位置 | 状态 |
|---|---|---|
| Poster（48×36 英寸横版，1 页） | `final/poster/QTIP_vLLM_poster.pdf` | 完成，待你们确认格式 |
| Poster 讲稿 + 14 个问答 | `final/poster/pitch_script.md` | 完成 |
| 书面报告（英文，16 页含参考文献和附录） | `final/report/QTIP_vLLM_report.pdf` | 草稿完成；Contributions 段待填 |
| 幻灯片 12 页 + 9 分钟讲稿（备用） | `final/slides/` | 完成 |
| 9 张图（PNG + SVG） | `final/figures/` | 完成，配色通过色盲检查 |
| 性能模型、trellis 实验、旋转消融 | `final/analysis/` | 完成，可在 CPU 上复现 |
| Q3 下游评测 | `final/eval/`、`final/eval/results/rtx4090/` | **12/15 已在租用的 RTX 4090 上跑完**，已写进报告、海报和幻灯片 |
| RTX 4090 测速（第三块 GPU，样本外检验） | `stage2/results/rtx4090/`、`stage2/results/kernels_rtx4090.json` | **12/15 跑完**，已写进报告（新表 6、8.1、8.2）、海报、幻灯片和讲稿，见 F.3 |
| 渲染工具 | `final/tools/` | 完成 |

## E. 我做过的质量检查

- 让一个独立的 agent 对照仓库原始数据（sweep JSON、kernel JSON、ppl CSV/JSON、docs/10、PR 描述）逐条核对了 poster、报告、讲稿里的每个数字。大部分正确；它找出的约 20 处问题（例如 Stage 1 AWQ 在并发 128 是 1.09× 不是 1.08×、"每权重 2^16 个值"应改为"每对权重从 2^16 个状态里选"、RTX 3090 的 148 写成了 149、"16 GB/token"实际约 15 GB）都已改正。
- 所有 PDF 都逐页渲染成图片检查过版面（poster 确认是 1 页）。
- 评测脚本的打分逻辑有本地自测；sbatch 通过 `bash -n` 语法检查。

## A. 需要尽快决定（影响 12/16 poster）

1. **Poster 的格式和模板。** 课程有没有规定尺寸、横竖版、学校模板或 logo？
   - 现在的做法：做了 48×36 英寸横版（`final/poster/QTIP_vLLM_poster.pdf`），海军蓝标题栏，没有放学校 logo。
   - 改尺寸只要改 `poster.html` 开头的 `@page` 和 `main` 的列宽，然后运行 `python final/tools/render.py poster`。
   - 需要谁：你确认课程要求（Canvas 或助教）。
2. **Poster 放不放"预测"。** 右栏有一个虚线框"Prediction, not yet measured"：模型预测 H200 上 QTIP 2-bit 在 batch 1 时是 BF16 的 0.58–0.88×。
   - 这是事先写下的可检验预测，算一个亮点；但如果评委觉得没测就别写，可以删掉。
   - 如果 Runxin 能在 H200 上跑一次 `sweep_all.sbatch`（只要 CONCURRENCIES=1），就能把预测变成实测。
   - 需要谁：三人一起决定。
3. **作者顺序和署名。** poster 上写的是 "Runxin Shao · Xiaoyao Yu · Yanzhe Xi"，照搬期中幻灯片的顺序。课程名写的是 "Foundations of Generative AI (CS 6180)"。课号对不对请确认。
4. **期末是 poster 还是 slides 讲解？** 期中计划写的是 12/16 poster。你最初选的是"期末汇报 PPT/演讲稿"，所以我**也做了一套 12 页的 16:9 幻灯片**（`final/slides/QTIP_vLLM_slides.pdf`）和约 9 分钟的三人讲稿（`final/slides/talk_script.md`）。如果期末只有 poster，幻灯片可以不用。幻灯片是 PDF，不是 .pptx：本机没有 python-pptx，装需要下载。如果一定要 .pptx，可以导入 Google Slides 或者我再转换。
5. **Poster 讲解分工。** 讲稿在 `final/poster/pitch_script.md`：60 秒版、3 分钟版（分三段，每人一段）、以及 14 个可能被问到的问题和答案。谁讲哪段需要定。
6. **Poster 内容取舍。** 现在 poster 上没有放 KV cache 柱状图和"预测 vs 实测"散点图（只在报告里），用顶部的 5 个数字卡片代替。如果觉得 poster 字太多，优先删左栏 "QTIP in one picture" 的第二段文字。

## B. 需要和 Runxin / Xiaoyao 确认

1. **贡献声明。** 仓库里所有提交都是 Runxin 的。报告里的 "Contributions" 一节需要三个人各自写清楚做了什么。
   - 现在的做法：报告里先留了占位符，我只写了 `final/` 里这些新增内容（图、性能模型、trellis 实验、poster、报告草稿、评测脚本）。
   - 不要把 Runxin 的工作写成你的。
2. **书面报告的格式。** 页数上限？必须用 NeurIPS/ACL 模板（LaTeX）吗？
   - 现在的做法：HTML 生成 PDF，单栏，长度约 8–10 页（含附录）。
   - 如果要求 LaTeX 模板，内容可以直接搬过去，图都是现成的 PNG/SVG。
3. **新加的分析要不要放进报告和 poster：**
   - `final/analysis/perf_model.py`：用 kernel 时间解释整体 TPOT（2/3-bit 误差 ≤7.7%），以及跨 GPU 的 roofline 式模型；
   - `final/analysis/tcq_demo.py`：一个纯 numpy 的小实验，说明 trellis 比标量量化更接近率失真下界（L=14 时补上了 90% 的差距）；
   - `final/analysis/incoherence_ablation.py`：在合成的重尾矩阵上做"旋转 × 量化器"消融。有意思的发现：如果每个矩阵单独训练 trellis 码本，不旋转也几乎一样好（0.072 vs 0.071）；旋转真正的作用是让**一个固定的高斯码本**（QTIP 的哈希码就是固定的）对所有矩阵都接近最优（固定码本下误差 0.155 → 0.071）。这个说法比"旋转让误差变小"更准确，但需要 Runxin 确认和论文的叙述不冲突；
   - `perf_model.py` 里新加的 `headroom()`：如果有一个"每步只解码一次、所有 token 共用"的理想 kernel，A100 上 4–128 并发能快 2.2–3.2 倍，但也只能和 BF16 打平。这是一个乐观上界（模型），不是实测。
   这些是我新做的，Runxin 和 Xiaoyao 还没看过。请他们检查一下方法是否站得住。
4. **4-bit 的组合误差偏大（+13–15%）。** docs/10 里写了 "QTIP 4-bit 那一列 torch.compile 没生效，实际会再小 15–30 µs"，这能解释一部分；但在并发 128 时差距约 0.22 ms/层，远大于 15–30 µs，报告里写的是 "部分原因已知、剩余部分尚未解释"。需要 Runxin 看一下 4-bit 的 kernel benchmark。
5. ~~**要不要把 `final/` 提交到仓库？**~~ **已解决**：12/15 按用户决定直接推到 main（提交 de69388）。
6. **给上游 vLLM 提 PR。** `stage2/PR_DESCRIPTION.md` 已经写好了。提不提、什么时候提、以谁的名义提，需要 Runxin 决定。
7. **GPTQ 对比。** 期中幻灯片的 Q3 写的是 "和 AWQ、GPTQ 比"，但仓库里只有 AWQ 的结果（`env/common.sh` 里有 `M_GPTQ4` 路径，可能已经下载了）。现在 poster 和报告都只和 AWQ 比。要不要补 GPTQ 的 perplexity 和速度？`final/eval/downstream.sbatch` 已经支持 `CONFIGS=gptq4`。
8. **课程关于 AI 工具使用的规定。** `final/` 里的分析、图、poster、报告草稿是在 AI 助手（Claude）帮助下完成的。如果课程要求声明 AI 使用，需要在报告的 Acknowledgements 里加一句。请你确认课程政策。
9. **报告里黄色高亮的 Contributions 段落是占位符**，提交前必须由三个人改成真实分工。

## C. 实验与集群

1. **Explorer 集群还没恢复**（12/12 起 MGHPCC 冷却故障，12/14 19:06 EST 最后一次查看时 courses-gpu 14 个节点全部 down，gpu-short 也是 down/drain）。所以 Explorer 上没有跑新实验；下游评测和 RTX 4090 测速改在租用的 GPU 上跑（见 C.2、F.3）。
2. **Q3 下游任务评测：12/15 已经在租用的 RTX 4090 上跑完**（Vast.ai，脚本 `final/cloud/run_all.sh`，结果在 `final/eval/results/rtx4090/`，配对检验用 `final/analysis/downstream_stats.py`）。
   - 结果：

     | | ARC-C acc | acc_norm | GSM8K flexible | strict |
     |---|---|---|---|---|
     | BF16 | 53.7 | 56.4 | 76.3 | 71.9 |
     | AWQ 4-bit | 52.0 | 53.8 | 71.3 | 70.6 |
     | QTIP 4-bit | 53.2 | 56.0 | 73.5 | 73.5 |
     | QTIP 3-bit | 50.1 | 53.8 | 70.1 | 70.1 |
     | QTIP 2-bit | 46.7 | 50.6 | 50.9 | 51.0 |

   - 结论：
     - **QTIP 3-bit 和 AWQ 4-bit 在四个指标上都没有显著差异**（同一批题配对检验，p 都 ≥ 0.06）。
     - **QTIP 4-bit 最接近 BF16**：ARC-C 差 0.4 个百分点，GSM8K 差 2.8 个百分点。
     - **2-bit 的 GSM8K 从 76.3 掉到 50.9。**困惑度只升了 20%，所以困惑度低估了多步推理的损失。
   - **GSM8K 以 flexible 为主要指标。**原因是 BF16 有 84 题用 "The answer is N." 作答，没有用 "#### N"，strict 会判错。量化模型只有 11–31 题这样。
   - **需要讨论的点：**
     - 这批数据是用户本人在租用的 4090 上跑的，不是在 Explorer 上跑的。报告的实验设置和致谢里已经写明。
     - 是否需要等集群恢复后在 A100 上复跑一遍？我认为没有必要：准确率和 GPU 无关，环境版本也一致。
     - 和 lm-eval 的差别（GSM8K 固定用训练集前 5 题作示例、不套 chat 模板）报告里已经说明，所以只能在我们自己的配置之间比较。
3. **L40S 只跑了 1 次**（A100 每个点 3 次）。报告里写明了。如果有时间，可以在 L40S 上补跑到 3 次。
4. **H200 测量**（如果 A.2 决定保留预测）。（更正：我之前担心 H200 驱动 570.86 跑不了 cu129，其实 `env/setup_vllm_env.sh` 里写明了正是为此选的 cu129 构建，CUDA 12.x 小版本兼容，没问题。H200 扫描没跑成只是因为排队。）
5. **我的 HW3 作业（12632099）还在排队。**HW3 已在租用的 V100-SXM2-32GB 上运行。拿到结果后应该在集群上 `scancel 12632099`，免得集群恢复后又白跑 8 小时。

## D. 我在仓库里发现的小问题（12/15 已全部处理）

> D.1、D.2 已按代码（提交 47ebd7b）改正 `docs/09`；D.3 的 BF16 例子已补进 `docs/10` 10.4 节的 L2 说明；D.4 在 `docs/10` 10.1 节本来就写了。

1. `docs/09_把QTIP接进vLLM.md` 写的是"≤8 个 token 走融合 kernel"，kernel 名叫 `_gemm_kernel`；代码里是 `FUSED_MAX_TOKENS = 4`，kernel 叫 `_gemv_kernel`。
2. `docs/09` 说改了 6 个文件，README 说 8 个文件（diff 里确实是 8 个）。
3. L40S 的 kernel benchmark 里，BF16 在 M>1 时的时间被 L2 缓存"美化"了：L40S 有 96 MB L2，qkv 的 BF16 权重 50 MB 放得下。例如 qkv BF16 在 M=1 是 69.3 µs，在 M=16 只有 20.7 µs。batch 1 的结论不受影响，但 M>1 的对比要注意。
4. A100 的 kernel benchmark 是在 **A100 PCIe** 上跑的，serving sweep 是在 **A100 SXM4** 上跑的。性能模型里已经按 PCIe 的带宽处理，图上也标了，但最好在 docs/10 里也写一句。

## F. 集群之外能在哪里跑（12/14 讨论后补充）

- **本机**：RTX 5070 Ti（16 GB，compute capability 12.0），32 GB 内存，A 盘剩 428 GB，C 盘只剩 12 GB。没有装 WSL。
  - vLLM 不支持原生 Windows，需要先装 WSL2 + Ubuntu，并且要装到 A 盘。装 WSL 需要管理员权限，可能要重启。
  - 能跑：QTIP 2/3/4-bit 和 AWQ 的 Q3 评测（都放得下）；QTIP 和 AWQ 的速度测试；单层 kernel 基准（包括 BF16）。
  - 跑不了或很慢：BF16 端到端（权重 16.07 GB 超过 16 GB 显存，只能用 CPU offload 跑准确率，很慢）、H200 测试、HW3（Qwen1.5-MoE 约 28.6 GB，而且作业指定 V100）。
  - 额外价值：5070 Ti 是第三种 GPU、新架构（Blackwell）。模型事先预测：QTIP 2-bit 单层比 BF16 快 1.6–2.3 倍，比 AWQ 慢（0.58–0.97 倍）。测完可以当作样本外检验。
  - 需要下载约 10 GB 的 pip 包和 20–40 GB 的模型（BF16 的 Llama 要 HuggingFace 账号并同意 Meta 协议）。需要你同意。
- **Google Colab**：免费的 T4 不行，因为我们的代码要求 compute capability ≥ 8.0，T4 是 7.5。付费版的 L4（24 GB）或 A100 可以。L4 正好在预测表里（预测比 BF16 快 3.0–3.4 倍）。
- **Kaggle**：免费的 T4 和 P100 都低于 8.0，跑不了。
- **按小时租云 GPU**（RunPod、Lambda、Vast.ai 等）：H200、L4、A100 都有，能做 H200 测试。要花钱、要注册，你们决定。
- **问助教或老师**：MGHPCC 停机影响全班，可以问有没有备用算力或统一延期。

### F.1 租 GPU 的价格（2026-12-14 查的，每张卡每小时，市场价每天都在变）

| GPU | 显存 | 在预测表里？ | Vast.ai（第三方机器，最低 / 中位） | RunPod（正规机房） | 其他 |
|---|---|---|---|---|---|
| RTX 3090 | 24 GB | 是，预测比 BF16 快 1.6–1.9 倍 | 约 $0.09–0.29 / $0.20 | $0.50 | |
| RTX 4090 | 24 GB | 是，预测比 BF16 快 2.3–2.8 倍 | 约 $0.27–0.33 / $0.47 | $0.89 | |
| L4 | 24 GB | 是，预测比 BF16 快 3.0–3.4 倍 | 不稳定 | $0.69 | Modal 约 $0.74 |
| A100 80GB | 80 GB | 已经测过 | 约 $0.44–0.47 / $0.80 | $2.09–2.19 | |
| H200 | 141 GB | 是，预测比 BF16 慢（0.58–0.88 倍） | 约 $1.71 起，中位 $4–5（报价很少） | $5.29 | Ori $3.50；Modal 约 $4.99 |

- **Modal 免费版每月送 $30 额度**，够用约 6 小时 H200，或约 13 小时 A100 40GB，或约 40 小时 L4。但它是 serverless 平台，需要额外写一个包装脚本。
- **Vast.ai 的坑：**机器"停止"后仍然按存储收费，只有"删除"才会停止计费。
- **选机器的要求：**计算能力 ≥ 8.0（T4、V100、P100 都不行）；显存 ≥ 24 GB 才能跑 BF16；驱动支持 CUDA ≥ 12.8；硬盘 ≥ 100 GB。
- **估算：**
  - 一张 4090 跑完 Q3 全部 5 个配置和速度测试，约 3–4 小时，Vast 上约 $1–2，RunPod 上约 $3–4。
  - H200 测速度约 1.5–2 小时，约 $5–11。
- **HuggingFace token：**在别人的机器上用只读 token，用完立即撤销。

### F.2 实际租用与运行记录（2026-12-15）

- **12/15 00:57 UTC 起在 Vast.ai 上跑。**机器是 RTX 4090 24 GB（Nevada，Machine ID 12425，$0.468/hr），驱动 615.71，Ubuntu 24.04。脚本是 `final/cloud/run_all.sh`，说明见 `final/cloud/README.md`。
- **发现团队的环境清单 `env/versions/env_vllm_freeze.txt` 被污染了：**
  - 清单里同时有 `numpy==1.26.4` 和 `contourpy==1.4.0`。后者要求 numpy ≥ 2，所以这份清单根本装不出来。
  - 清单里写 `triton==3.4.0`，但 `torch==2.13.0+cu129` 在依赖里写死了 `triton==3.7.1`。
  - 这正是 `env/common.sh` 注释记的那个坑：`~/.local` 里的旧包被 `pip freeze` 一起导出了。实际跑实验时设置了 `PYTHONNOUSERSITE=1`，用的应该是 numpy 2.x 和 triton 3.7.1。
  - 云端按 `env/setup_vllm_env.sh` 的命令安装，关键组件和团队完全一致：vLLM 0.32.0+cu129、torch 2.13.0+cu129、transformers 5.19.0、flashinfer 0.7.0.post1、datasets 5.2.0、tokenizers 0.23.3。差异记在 `final/cloud/runs/rtx4090/freeze_diff.txt`。
  - **请 Runxin 在 Explorer 上设置 `PYTHONNOUSERSITE=1` 后重新导出一份清单**，并确认实验时的 triton 版本：`python -c "import triton; print(triton.__version__)"`。
- **机器自带 CUDA 13.4 工具链（设置了 `CUDA_HOME`）。**脚本把它屏蔽了，和 Explorer 一样只用 wheel 自带的 CUDA 12.9 运行库。
- **HuggingFace 提示机房这个 IP 的匿名下载量偏大，可能限速。**实际速度约 180 MB/s，没受影响。如果下次被限速，需要用户自己的只读 token。

### F.3 RTX 4090 测速结果和需要讨论的点（2026-12-15）

- **做了什么。**4090 上跑了 kernel 基准（`stage2/bench_kernels.py`，和 A100/L40S 同一个脚本），以及 serving sweep（5 个配置，并发 1/4/16/64，每个点 2 次重复，两次差别 < 0.05 ms）。原始数据在 `stage2/results/rtx4090/`，环境记录在 `final/cloud/runs/rtx4090/`。
- **性能模型完全没改**，A100/L40S 的数字一个都没变（`perf_model.json` 里原有字段和之前逐字相同）。只是新加了一个 `out_of_sample_rtx4090` 字段，还有 `perf_model.py` 里的 `out_of_sample()` 函数。
- **结果：**
  - **batch 1 的比值都落在事先预测的区间里。**QTIP 2-bit 对 BF16：预测 2.32–2.77 倍，实测 2.52 倍。对 AWQ：预测 0.84–0.98 倍，实测 0.93 倍。
  - **但绝对时间都比预测快 12–15%：**BF16 16.8 ms（区间中点 19.4），AWQ 6.2 ms（6.9），QTIP 2-bit 6.7 ms（7.6）。原因有两个：4090 的 BF16 带宽利用率约 93%（A100 79%，L40S 86%）；它每 SM 每个额定时钟解码的状态数比 L40S 多 16%，可能是实际时钟高于额定的 2.52 GHz，但 L40S 没有时钟记录，没法确认。报告里写成"比值比绝对时间可靠"。
  - **组合公式（无拟合参数）在 4090 上新增 12 个点。**并发 1、16、64 时三种位宽都在 5.5% 以内，A100 上 4-bit 偏高 13–15% 的问题这里没有出现。并发 4 时偏高 7.6–14.8%（2-bit 是 11.1%）。
  - **并发 4 时 QTIP 2-bit 仍比 BF16 快 1.26 倍**（A100 上已经只有 0.35–0.48 倍）。16 并发以上降到 0.45–0.51 倍，每步比 BF16 多 21–24 ms，和 A100 的 22–25 ms 接近。
  - **24 GB 卡上 KV cache 容量：**QTIP 2-bit 130k token，BF16 44k，是 2.98 倍（A100 上 24 GB 预算时是 2.34 倍）。海报上 KV 那块 tile 改成了 2.98 倍。
- **需要讨论 / 请 Runxin 看：**
  1. **kernel 基准不清 L2 缓存。**4090 的 L2 有 72 MB，能装下 BF16 的 `o_proj`（34 MB），测出来是 DRAM 带宽的 1.75 倍，属于虚高。这会让组合公式在 4090 上多算约 0.5 ms/token。L40S（96 MB L2）上也有类似隐患，报告的 threats (iii) 已写明。如果要修，`bench_kernels.py` 每次计时前要换一份权重或者冲刷 L2。这样会改变 A100/L40S 已有的 kernel 数字，所以我没动。
  2. **这台 4090 的功耗上限被机房设成 400 W（默认 450 W）**，报告里写了。batch 1 主要受带宽限制，影响应该不大，但严格说和"标准 4090"不完全相同。
  3. **报告 Contributions 段的草稿我改成了：**Yanzhe 负责下游评测和 RTX 4090 的运行。原来写的"Runxin: all GPU experiments (Stages 1–2)"保留不动，请大家一起确认措辞。
  4. **4090 实例已经可以销毁**，结果全部在本地仓库里（`final/cloud/runs/results_rtx4090_20261215T0252Z.tar.gz` 是完整打包）。

