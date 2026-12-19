# Verification and single-matrix kernel records

The report cites three results that come from notes rather than from a table-generating script: the
verification ladder (Table 2), the single-matrix kernel times (Section 7.5), and the tensor-core kernel trial
(Section 7.5). The scripts that produced them are in `stage2/`. Their logs were not committed, except the raw output
of the tensor-core trial (`stage2/results/medium_batch_dot_a100.txt`). We recorded the outputs during the project in
Chinese notes (`docs/08`, `docs/09`, `docs/10`). Those notes were removed from the tree on 2026-12-18 and remain in
the git history at commit ae47603 (https://github.com/RunxinShao/qtip_vllm_project/tree/ae47603/docs). This file is an
English translation of the cited passages. The numbers are unchanged, and each section names the passage it comes from.

## 1. Weight decoding and layer outputs (levels 1 and 2)

*Source: `docs/08` (QTIP format and reference implementation), section 8.8 (commit ae47603).*

`stage2/qtip_reference.py` is a plain-PyTorch reference implementation of the QTIP format. Its
functions follow the format step by step: `repack`, `states`, `codebook`, `state_positions` and `dequantize`,
`hadamard`, `linear`.

Method (`stage2/dump_official_layer.py` + `stage2/check_reference.py`): in the
official QTIP environment, the official `QuantizedLinear` exports the decoded weights Ŵ of the 7 matrices of layer 0,
and their outputs for a fixed input. In the vLLM environment, the reference implementation recomputes both, and the
two are compared.

| | Level 1: Ŵ bit-identical | Level 2: relative output error (batch 16) | batch 1 (against the official fused kernel) |
|---|---|---|---|
| 2/3/4-bit × 7 matrices | **21/21 identical** | 0 (power-of-two dimensions) to 4.3e-4 (dimension 14336) | about 1e-3 |

The error of about 1e-3 in the batch-1 column is the difference between the official code's own two paths (the fused
kernel's output skips an fp16 rounding step). It is not an error of ours.

## 2. Tests of the vLLM integration

*Source: `docs/09` (integrating QTIP into vLLM), section 9.8 (commit ae47603).*

| Level | Check | Result | How to run |
|---|---|---|---|
| 1 | Decoded Ŵ bit-identical to the official code | 21/21 | `stage2/sbatch/dump_ref.sbatch` + `check_ref.sbatch` |
| 2 | Layer outputs against the official code | ≤ 4.3e-4 (reference implementation), ≈ 1.6e-3 (inside vLLM) | as above; inside vLLM: `stage2/sbatch/debug_layer.sbatch` |
| kernel | Triton decoding bit-identical to plain-PyTorch decoding; fused GEMV with 1 and 3 tokens matches the reference | 6/6 passed (A100, L40S) | `tests/kernels/quantization/test_qtip.py` (in the vLLM patch) |
| config | Unsupported configurations (K=5, td_x=8, split_for_tp, skip_list) rejected when the config is parsed | 4/4 passed | `tests/quantization/test_qtip.py` (in the vLLM patch) |
| 3 | End-to-end generation (1 request through the fused kernel, 16 through decode + cuBLAS) | passed (A100, L40S) | `tests/quantization/test_qtip.py` |
| 4 | Wikitext2 / C4 perplexity within 0.02 of the official evaluation | largest difference 0.0025 | `stage2/sbatch/ppl_qtip_vllm.sbatch` |
| lint | pre-commit (ruff, mypy, typos, SPDX headers, tests registered in CI, ...) | all passed | `pre-commit run --files ...` |
| regression | vLLM's own tests that cover the code paths we changed (below) | identical on our branch and on unmodified v0.32.0: 639 passed / 5 skipped / 8 failed (all 8 need the gated meta-llama repositories) | `stage2/sbatch/regression.sbatch` (`MODE=dev` / `MODE=base`) |

The regression tests are the vLLM tests that exercise the code we changed:

| Test | Why |
|---|---|
| `tests/quantization/test_register_quantization_config.py` | the quantization-method registry (we added `qtip`) |
| `tests/quantization/test_quantization_config_args.py`, `test_config_utils.py` | parsing and validation of quantization configs |
| `tests/config/test_model_arch_config.py`, `tests/test_config.py` | model config loading (we changed `get_config`) |
| `tests/test_quantization_revision_pin.py` | revision pinning of quantized models |
| `tests/transformers_utils/` | the directory of `transformers_utils/config.py` |
| `tests/kernels/quantization/test_hadacore.py` | the Hadamard kernel we reuse |

The same tests ran on our branch and on **unmodified** v0.32.0, and the lists of failures are identical, line by line.
The 8 failures therefore come from the environment (the cluster's Hugging Face account has no access to the gated Llama
repositories), not from our change.

| Perplexity | Wikitext2, vLLM | official | C4, vLLM | official |
|---|---|---|---|---|
| 2-bit | 7.8192 | 7.8195 | 9.1987 | 9.1991 |
| 3-bit | 6.8035 | 6.8039 | 8.3138 | 8.3145 |
| 4-bit | 6.6066 | 6.6091 | 8.1279 | 8.1280 |

## 3. Single-matrix kernel times and the tensor-core trial (A100)

*Source: `docs/10` (performance evaluation and analysis), section 10.2 (commit ae47603).*

**One token (batch-1 decoding), a single matrix:**

| 4096×4096, 1 token | Time | Weights read | Effective bandwidth |
|---|---|---|---|
| BF16 (cuBLAS) | ~19.5 µs | 33.5 MB | ~1.7 TB/s (close to peak) |
| QTIP 2-bit, official CUDA kernel | 12.6 µs | 4.2 MB | 333 GB/s |
| QTIP 2-bit, our Triton kernel | 17.7 µs | 4.2 MB | 237 GB/s |
| QTIP 4-bit, official CUDA kernel | 13.5 µs | 8.4 MB | 622 GB/s |

The key observation: **the official kernel is as fast at 2 bits as at 4 bits** (12.6 vs. 13.5 µs). If bandwidth were
the bottleneck, reading half the data would take half the time. On the A100, QTIP's time is therefore set by how many
trellis states it can decode per second (each state needs a window read, a shift, a hash multiplication, a table
lookup, a sign flip and two multiply-adds), not by how many bytes it can read per second. Scripts:
`stage2/bench_official_kernel.py` (official kernel) and `stage2/bench_kernels.py` (ours).

**Could a fused kernel also serve medium batches?** We tried one: each program decodes a small block of weights
(32×64) into registers and multiplies it with 16 or 64 tokens on the tensor cores (`tl.dot`), which skips writing the
whole matrix out in fp16 and reading it back (`stage2/kernel_ab.py`, `AB_MODE=dot`; raw output in
`stage2/results/medium_batch_dot_a100.txt`). The criterion, fixed in advance: integrate it only if it is at least
1.5× faster than decode-then-cuBLAS at 8–64 tokens.

| A100, single matrix | 8 tokens | 16 tokens | 64 tokens |
|---|---|---|---|
| 2-bit 4096×4096 | 1.48× | 1.07× | 0.22× |
| 2-bit 14336×4096 | 1.70× | 1.24× | 0.24× |
| 4-bit 4096×4096 | 1.51× | 1.12× | 0.23× |
| 4-bit 14336×4096 | 1.69× | 1.24× | 0.24× |

(Speed-up of the fused kernel over decode-then-cuBLAS; below 1 means slower.)

It helps clearly only around 8 tokens and is 4× slower at 64 tokens. The reason is the model above: inside the fused
kernel every group of tokens **decodes the weights again**, so the number of decodes grows with the batch, while
decode-then-cuBLAS decodes once regardless of the number of tokens. The saved fp16 write and read-back (about 67 MB for
4096×4096, about 35 µs on an A100) does not pay for the repeated decoding. The kernel missed the criterion and was
**not integrated**; the implementation keeps its two paths.
