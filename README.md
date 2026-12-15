# QTIP × vLLM

研究问题：QTIP 这类 trellis 量化在低比特下的质量优势，在 vLLM 高并发 serving 下是否仍然值得它的解码代价？
基座：Llama-3.1-8B-Instruct。完整计划见上级目录的《QTIP × vLLM 量化项目：完整流程大纲.md》。

**教学文档从 [`docs/00_学习路线.md`](docs/00_学习路线.md) 开始读。**

## Final results (CS 6180 final project, team 9, poster #21)

- **Write-up:** [`final/report/QTIP_vLLM_report.pdf`](final/report/QTIP_vLLM_report.pdf) (16 pages; source `final/report/report.html`)
- **Poster:** the printed poster #21 (36 × 24 in) was submitted to the course folder on Dec 11. A longer version with the later results is [`final/poster/QTIP_vLLM_poster.pdf`](final/poster/QTIP_vLLM_poster.pdf), with a pitch script in [`final/poster/pitch_script.md`](final/poster/pitch_script.md).
- **Everything else** (analysis code, figures, downstream evaluation, rented-GPU scripts): [`final/README.md`](final/README.md).

Main findings (Llama-3.1-8B-Instruct, vLLM 0.32):

- **Quality.** QTIP 3-bit matches AWQ 4-bit in perplexity and in ARC-Challenge and GSM8K accuracy with 28% fewer bits. QTIP 4-bit stays within 0.4 points of BF16 on ARC-Challenge. QTIP 2-bit loses 25 points on GSM8K although its perplexity rises by only 20%.
- **Memory.** Within 24 GB, QTIP 2-bit fits 2.3–3.0× as many KV-cache tokens as BF16.
- **Speed.** At batch 1, QTIP 2-bit is 2.92× faster than BF16 on an L40S and 2.52× faster on an RTX 4090, but only ties BF16 on an A100. With four or more concurrent requests it falls to 0.33–0.48× BF16 on the A100, because its decoding work is not shared across the batch.
- **Performance model.** Substituting measured kernel times into the BF16 step time predicts the end-to-end time per output token within 7.7% (2/3-bit, A100 and L40S) and within 11% on an RTX 4090. A roofline-style model fixed before the RTX 4090 was measured predicted QTIP 2-bit at 2.32–2.77× BF16 and 0.84–0.98× AWQ there; we measured 2.52× and 0.93×.

## Install, headline result in one command, data sources

- **Install.** On Explorer, steps 0–2 of "复现步骤" below build the two environments and download the models. Without the cluster, one command on any Linux GPU machine with compute capability ≥ 8.0 and ≥ 24 GB of memory sets up the environment, downloads and checksums the models, and runs the evaluations, kernel benchmarks and serving sweep: `bash final/cloud/run_all.sh` (details in [`final/cloud/README.md`](final/cloud/README.md)).
- **Headline result** (QTIP 2-bit is 2.9× faster than BF16 for one user on an L40S):

  ```bash
  sbatch --gres=gpu:l40s:1 --export=ALL,TAG=l40s,CONCURRENCIES=1 stage2/sbatch/sweep_all.sbatch   # writes stage2/results/l40s/
  ```

  Every table and figure of the write-up can then be recomputed on a CPU from the measurements in this repository: see "Rebuild everything" in [`final/README.md`](final/README.md).
- **Data.**
  - Models (Hugging Face, downloaded by [`scripts/download_models.sh`](scripts/download_models.sh)): `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16; its safetensors shards are byte-identical to meta-llama's), `relaxml/Llama-3.1-8b-Instruct-QTIP-{2,3,4}Bit` (the official QTIP checkpoints), `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`.
  - Datasets: Wikitext-2 and C4 for perplexity ([`stage1/dump_ppl_tokens.py`](stage1/dump_ppl_tokens.py)); `allenai/ai2_arc` (ARC-Challenge) and `openai/gsm8k` for downstream accuracy ([`final/eval/downstream.py`](final/eval/downstream.py)).
  - Serving workload: random prompts, 128 input and 512 output tokens ([`stage1/sweep_serving.sh`](stage1/sweep_serving.sh)).
- **From a number to its file.** Appendix A of the write-up maps each section to the script that produces it. Raw measurements are in `stage1/results/`, `stage2/results/{a100,l40s,rtx4090}/` and `final/eval/results/`; analysis outputs are in `final/analysis/out/`.

## 第 2 阶段：QTIP 已接进 vLLM

**代码**：[`RunxinShao/vllm` 的 `qtip` 分支](https://github.com/RunxinShao/vllm/tree/qtip)（基于 v0.32.0，1 个 commit，8 个文件 +520 行，[完整 diff](https://github.com/RunxinShao/vllm/commit/47ebd7b91d92d5139c31f915b01dda3a0f2d5296)）。按存储格式自己重写（官方实现是 GPL），Triton kernel，可直接 `vllm serve relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit`。

- **正确性**：第 0 层全部矩阵解码结果与官方逐位相等（21/21）；vLLM 内 PPL 与官方差 ≤ 0.0025（2/3/4-bit，Wikitext2 与 C4）；kernel 测试、配置测试、端到端测试通过；vLLM 自带的相关回归测试和原版 v0.32.0 结果完全一致。
- **性能**（TPOT，输入 128 / 输出 512）：L40S、batch 1 时 BF16 21.3 ms，AWQ 4-bit 7.6 ms，QTIP 2-bit **7.3 ms（2.9×）**，3-bit 8.9 ms，4-bit 9.0 ms。A100 上 batch 1 时 2-bit 只和 BF16 打平（1.00×，AWQ 2.16×）；并发 ≥ 16 时 QTIP 只有 BF16 的 0.33–0.47 倍（每步要把整个模型解码一遍，约 24 ms）。24 GB 显存预算下 QTIP 2-bit 的 KV cache 是 BF16 的 2.34 倍。原因和完整分析见 [`docs/10`](docs/10_性能评测与分析.md)；H200 的扫描还在排队。
- **支持哪些模型**：见 [`docs/09`](docs/09_把QTIP接进vLLM.md) 9.10 节的表。
- **讲解**：[`docs/08`](docs/08_QTIP格式与参考实现.md)（格式与参考实现）、[`docs/09`](docs/09_把QTIP接进vLLM.md)（vLLM 集成逐文件讲解）、[`stage2/incoherence_demo.py`](stage2/incoherence_demo.py)（Hadamard 旋转的 numpy 小实验，不需要 GPU）。
- **PR 草稿**：[`stage2/PR_DESCRIPTION.md`](stage2/PR_DESCRIPTION.md)（还没提交给 vLLM 官方）。

## 中期结果一览（第 1 阶段，A100-SXM4-80GB）

**质量**（Wikitext2，ctx 8192）：官方脚本复现 QTIP 论文 Table 8，四个数字与论文的最大差为 0.004。vLLM 管线测出的 BF16 与官方脚本相差 0.001。

| BF16 | QTIP 4-bit | QTIP 3-bit | QTIP 2-bit | AWQ W4（社区，vLLM） |
|---|---|---|---|---|
| 6.500 | 6.609 | 6.804 | 7.820 | 6.808 |

**速度**（vLLM 0.32，输入 128 / 输出 512，3 次重复）：AWQ W4 相对 BF16 的 TPOT 加速比从并发 1 时的 2.16× 降到并发 128 时的 1.09×；在 24 GB 显存预算下，KV 容量是 BF16 的 2.22 倍。

**旧代码审查**：[`review/old_code_issues.md`](review/old_code_issues.md)。旧代码无法加载任何官方 QTIP checkpoint，共列出 20 条问题。

**Slides**：[`slides/QTIP_vLLM_midterm.pptx`](slides/QTIP_vLLM_midterm.pptx)（讲稿在备注里）。

## 复现步骤（在 Explorer 上）

```bash
# 0. 笔记本 -> 集群
rsync -az --exclude review/old_branch_snapshot ./ explorer:qtip_vllm_project/
ssh explorer && cd ~/qtip_vllm_project && mkdir -p /scratch/$USER/qtip_vllm/logs
git clone https://github.com/Cornell-RelaxML/qtip.git /scratch/$USER/qtip_vllm/qtip   # 本项目用 commit e90c668

# 1. 两套环境（CPU 节点上构建）
sbatch --export=ALL,WHICH=vllm env/build_envs.sbatch     # vLLM 0.32.0+cu129
sbatch --export=ALL,WHICH=qtip env/build_envs.sbatch     # QTIP 官方：torch 2.4.0 + 自编译 kernel

# 2. 下载模型 + 统一 tokenizer（环境 A 装好后）
sbatch scripts/download.sbatch

# 3. 实验（GPU）
sbatch stage1/sbatch/ppl_qtip_official.sbatch    # 官方 eval_ppl.py：BF16 + QTIP 2/3/4
sbatch stage1/sbatch/ppl_vllm.sbatch             # vLLM 内 PPL：BF16 + AWQ
sbatch stage1/sbatch/sweep.sbatch                # 并发扫描：BF16 + AWQ
#    想换卡：sbatch --gres=gpu:a100:1 ...（速度数字必须同卡比较）

# 4. 汇总 + slides（任何有 pandas/matplotlib/python-pptx 的机器）
python stage1/analyze.py
python slides/build_deck.py
```

已知的环境坑（详见 docs/02）：H200/A100 节点驱动只支持到 CUDA 12.8，vLLM 必须用 cu129 构建；torchcodec 要用 0.16.0+cu129；`~/.local` 里的旧 numpy 会遮蔽环境（`PYTHONNOUSERSITE=1`）；集群的 `http_proxy` 会拦截 localhost 请求（`no_proxy`）；社区 GPTQ 模型的 `desc_act=True` 已不被 vLLM 0.32 支持。

## 目录

```
env/        common.sh（路径与环境变量）· setup_*.sh · versions/（版本记录，交付物）
scripts/    download_models.sh · prepare_models.py（tokenizer 统一与验证）
stage1/     dump_ppl_tokens.py · ppl_vllm.py · sweep_serving.sh · analyze.py · sbatch/ · results/ · figures/
stage2/     qtip_reference.py（参考实现）· dump_official_layer.py / check_reference.py（第 1、2 级）
            debug_vllm_layer.py · bench_kernels.py · bench_official_kernel.py · kernel_lab.py / kernel_ab.py / tune_kernels.py
            incoherence_demo.py · analyze.py · setup_dev_tree.sh / setup_test_venv.sh · sbatch/ · results/ · figures/ · PR_DESCRIPTION.md
review/     old_code_issues.md · old_branch_snapshot/
slides/     QTIP_vLLM_midterm.pptx · build_deck.py · email_to_TA_draft.md
docs/       00–10 教学文档
final/      期末交付物：report/ · poster/ · slides/ · figures/ · analysis/ · eval/ · cloud/ · DISCUSSION.md
```

