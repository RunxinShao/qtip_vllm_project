# QTIP × vLLM: trellis-coded weight quantization in a serving engine

CS 6180 Foundations of Generative AI (Fall 2026, Northeastern University), final project of team 9 (poster #21).
Runxin Shao, Yanzhe Xi, Xiaoyao Xu.

**Question.** QTIP is one of the most accurate 2–4-bit weight-only quantization methods for LLMs, but its speed was
only measured for one request at a time with its own kernels, and vLLM could not run it. Does its quality advantage
survive inside a serving engine, with batching and many concurrent users, and on which GPUs is it worth its
decoding cost?

**What we did.** We implemented QTIP as a quantization method in vLLM v0.32 (Triton kernels written from the storage
format), verified it against the official code down to bit-identical weights, and measured quality and serving
speed of Llama-3.1-8B-Instruct in BF16, AWQ 4-bit (the baseline) and QTIP 2/3/4-bit on four GPUs. Two small
performance models explain the measurements; one was fixed before two of the GPUs were measured and predicted them.

## Deliverables

| | Where |
|---|---|
| Write-up (PDF) | [`final/report/QTIP_vLLM_report.pdf`](final/report/QTIP_vLLM_report.pdf), source [`final/report/report.html`](final/report/report.html) |
| vLLM implementation (the code behind every QTIP number) | [`vllm_patch/`](vllm_patch/) (one commit on vLLM v0.32.0, 8 files, +520 lines), also the [`qtip` branch of our vLLM fork](https://github.com/RunxinShao/vllm/tree/qtip) |
| Experiments, raw measurements, analysis | this repository (layout below) |
| Poster | the printed poster #21 (36 × 24 in) was submitted to the course folder on Dec 11; a longer version is [`final/poster/QTIP_vLLM_poster.pdf`](final/poster/QTIP_vLLM_poster.pdf) |

## Main results

Llama-3.1-8B-Instruct, vLLM 0.32, 128 input / 512 output tokens. Every number links to the file it comes from.

| Result | Number | Raw data |
|---|---|---|
| Correctness: vLLM vs. official perplexity (2/3/4-bit, Wikitext2 and C4) | max gap 0.0026 | [`stage1/results/summary_ppl.csv`](stage1/results/summary_ppl.csv), [`stage2/results/ppl/`](stage2/results/ppl/) |
| Quality per bit: QTIP 3-bit vs. AWQ 4-bit, Wikitext2 perplexity | 6.80 vs. 6.81 with 28% fewer bits | same |
| Reasoning at 2 bits: GSM8K, QTIP 2-bit vs. BF16 | 50.9% vs. 76.3% | [`final/eval/results/rtx4090/`](final/eval/results/rtx4090/) |
| **Batch-1 speed-up of QTIP 2-bit over BF16** | **L40S 2.92×, RTX 4090 2.52×, A100 1.00×, H200 0.68×** | [`stage2/results/{l40s,rtx4090,a100,h200}/sweep/`](stage2/results/) |
| Under load (4–128 concurrent requests), QTIP vs. BF16 | 0.33–0.48× (A100), 0.25–0.39× (H200) | [`stage2/results/a100/sweep/`](stage2/results/a100/sweep/), [`stage2/results/h200/sweep/`](stage2/results/h200/sweep/) |
| KV-cache capacity in 24 GB, QTIP 2-bit vs. BF16 | 2.34× (A100), 2.72× (H200), 2.98× (RTX 4090) | `stage2/results/*/sweep/*/kv_cache_util*.txt` |
| Frozen model vs. later measurements, QTIP 2-bit / BF16 at batch 1 | RTX 4090: predicted 2.32–2.77×, measured 2.52×; H200: predicted 0.58–0.88×, measured 0.68× | [`final/analysis/out/perf_model.json`](final/analysis/out/perf_model.json) |

Negative results are part of the answer: QTIP at best ties BF16 on the A100 and is slower on the H200, it is 2–4× slower under
concurrent load, a medium-batch tensor-core kernel missed its acceptance criterion, and the performance model
mispredicted AWQ on the H200 (write-up, Section 9).

## Install

The QTIP numbers need the vLLM patch above and a GPU with compute capability ≥ 8.0 (A10, L4, RTX 3090/4090, L40S,
A100, H100, H200). Three ways, from the cheapest:

**A. CPU only: recompute every table and figure from the committed measurements** (a few minutes):

```bash
pip install numpy matplotlib pypdf
python final/analysis/perf_model.py && python final/analysis/downstream_stats.py
python final/analysis/report_tables.py      # prints every table of the write-up with its source files
python final/analysis/make_figures.py       # all figures into final/figures/
```

**B. Any Linux GPU machine** (≥ 24 GB, driver for CUDA ≥ 12.8): one script builds the environment from
[`env/versions/env_vllm_freeze.txt`](env/versions/env_vllm_freeze.txt), overlays the QTIP commit's files on the installed vLLM, downloads and checksums the
models, and runs the evaluations, kernel benchmarks and serving sweep (about 2 h on an RTX 4090). Details:
[`final/cloud/README.md`](final/cloud/README.md).

```bash
bash final/cloud/run_all.sh                       # or PHASES="sweep" for the speed runs only
```

**C. Northeastern's Explorer cluster (how the results were produced).** Paths and environment variables are in
[`env/common.sh`](env/common.sh).

```bash
rsync -az ./ explorer:qtip_vllm_project/                                           # laptop -> cluster
git clone https://github.com/Cornell-RelaxML/qtip.git /scratch/$USER/qtip_vllm/qtip  # official code, commit e90c668
sbatch --export=ALL,WHICH=vllm env/build_envs.sbatch     # env A: vLLM 0.32.0 + cu129
sbatch --export=ALL,WHICH=qtip env/build_envs.sbatch     # env B: official QTIP (torch 2.4.0, its CUDA kernels)
sbatch scripts/download.sbatch                           # models + one shared tokenizer
sbatch stage2/setup_dev_tree.sh                          # editable copy of the installed v0.32.0 wheel
# on the laptop: put the QTIP branch over that copy (it only changes Python/Triton files)
git clone -b qtip https://github.com/RunxinShao/vllm.git vllm-qtip
rsync -a vllm-qtip/vllm vllm-qtip/tests vllm-qtip/pyproject.toml explorer:/scratch/$USER/qtip_vllm/vllm-dev/
```

Known cluster pitfalls (drivers up to CUDA 12.8, `~/.local` shadowing, the HTTP proxy and localhost) are handled in
[`env/common.sh`](env/common.sh).

## Headline result in one command

QTIP 2-bit is 2.9× faster than BF16 for one user on an L40S (and, with `TAG=h200` on an H200, 0.68×):

```bash
sbatch --gres=gpu:l40s:1 --export=ALL,TAG=l40s,CONCURRENCIES=1 stage2/sbatch/sweep_all.sbatch   # writes stage2/results/l40s/
```

The job serves all five configurations one after another on the same GPU and writes one `vllm bench serve` JSON per
configuration and concurrency. `python final/analysis/report_tables.py` then prints the table (Table 7 of the
write-up) from those files.

## Data

- **Models** (Hugging Face, downloaded by [`scripts/download_models.sh`](scripts/download_models.sh), none gated):
  `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16; its safetensors shards are byte-identical to meta-llama's),
  `relaxml/Llama-3.1-8b-Instruct-QTIP-{2,3,4}Bit` (the official QTIP checkpoints),
  `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (baseline). The rented-GPU run records each repository's hub
  commit in [`final/cloud/runs/rtx4090/model_revisions.json`](final/cloud/runs/rtx4090/model_revisions.json).
- **Datasets:** Wikitext-2 (test) and C4 (first 1,100 validation documents) for perplexity
  ([`stage1/dump_ppl_tokens.py`](stage1/dump_ppl_tokens.py)); `allenai/ai2_arc` (ARC-Challenge test) and `openai/gsm8k`
  (test) for task accuracy ([`final/eval/downstream.py`](final/eval/downstream.py)).
- **Serving workload:** random prompts from `vllm bench serve`, 128 input and 512 output tokens, concurrency 1–128
  ([`stage1/sweep_serving.sh`](stage1/sweep_serving.sh)).

## From a number in the write-up to the file that produced it

`python final/analysis/report_tables.py` recomputes Tables 3–12 and B1 of the write-up from the raw files and writes
them, each with the files it read, to [`final/analysis/out/report_tables.md`](final/analysis/out/report_tables.md).
Appendix A of the write-up has the same map:

| Write-up | Raw data | Produced by |
|---|---|---|
| Table 2 (verification) | recorded in [`docs/verification_records.md`](docs/verification_records.md) §1–2 | `stage2/check_reference.py`, `stage2/debug_vllm_layer.py`, `stage2/sbatch/{dump_ref,check_ref,debug_layer,vllm_tests,regression}.sbatch` |
| Table 3, Fig. 2 (perplexity) | `stage1/results/ppl/*.json`, `stage1/results/summary_ppl.csv`, `stage2/results/ppl/*.json` | `stage1/ppl_vllm.py`, `stage1/sbatch/ppl_qtip_official.sbatch`, `stage2/sbatch/ppl_qtip_vllm.sbatch` |
| Table 4, Fig. 2 (ARC-C, GSM8K), paired tests | `final/eval/results/rtx4090/*.json`, `*_samples.jsonl` | `final/eval/downstream.py`, `final/analysis/downstream_stats.py` |
| Tables 5–8, Figs. 3–4 (TPOT, TTFT, throughput, KV tokens) | `stage2/results/{a100,h200,l40s,rtx4090}/sweep/{config}/c{N}_rep{k}.json`, `kv_cache_util*.txt`, server logs in `logs/` | `stage2/sbatch/sweep_all.sbatch` → `stage1/sweep_serving.sh` |
| Section 7.5, Fig. 5, Table B1 (kernel times) | `stage2/results/kernels_{a100,l40s,rtx4090}.json`, `stage2/results/medium_batch_dot_a100.txt`; single-matrix times in [`docs/verification_records.md`](docs/verification_records.md) §3 | `stage2/bench_kernels.py`, `stage2/bench_official_kernel.py`, `stage2/kernel_ab.py` |
| Section 8, Tables 9–12, Figs. 7–8 (performance model) | `final/analysis/out/perf_model.json` | `final/analysis/perf_model.py` |
| Section 2.3, Fig. 1 (trellis demo) | `final/analysis/out/{tcq_demo,incoherence_ablation}.json` | `final/analysis/tcq_demo.py`, `final/analysis/incoherence_ablation.py` |
| All figures | – | `final/analysis/make_figures.py` (reads only the files above) |

## Repository layout

```
vllm_patch/  the QTIP implementation for vLLM v0.32.0 (git format-patch of the fork's qtip branch) + README
env/         common.sh (paths, environment variables) · setup_*.sh · build_envs.sbatch · versions/ (package lists)
scripts/     download_models.sh · prepare_models.py (shared tokenizer)
stage1/      midterm: perplexity (ppl_vllm.py, official eval), serving sweep (sweep_serving.sh), results/
stage2/      QTIP in vLLM: reference decoder (qtip_reference.py), verification (check_reference.py,
             debug_vllm_layer.py), kernel benchmarks (bench_kernels.py, bench_official_kernel.py, kernel_ab.py),
             incoherence_demo.py, sbatch/, results/{a100,h200,l40s,rtx4090}/
final/       write-up (report/), poster/, analysis/ (performance model, statistics, tables, figures),
             eval/ (ARC-C, GSM8K), cloud/ (one-command runner for a rented GPU), figures/, tools/render.py
docs/        verification_records.md: the verification ladder (Table 2) and single-matrix kernel times (Section 7.5)
```
