# [Quantization] Add QTIP (HYB code) weight-only quantization

> Draft for the upstream PR. Sections marked TODO are filled from the final runs.

## Purpose

Serve the published [QTIP](https://arxiv.org/abs/2406.11235) checkpoints
(e.g. `relaxml/Llama-3.1-8b-Instruct-QTIP-{2,3,4}Bit`) in vLLM. QTIP reaches
near-lossless 4-bit and usable 2-bit quality (Llama-3.1-8B-Instruct Wikitext2
PPL: BF16 6.50, QTIP 4-bit 6.61, 3-bit 6.80, 2-bit 7.82), so a 2-bit 8B model
needs 3.9 GB of weights instead of 16 GB.

Closes #11416 (closed as stale; feature request for QTIP).

**Not a duplicate**: no open PR mentions QTIP
(`gh pr list --repo vllm-project/vllm --state open --search QTIP` is empty).

## Design

- `QTIPConfig` accepts only the format the published checkpoints use (HYB code,
  L=16, V=2, 9-bit codebook, 16x16 tiles, K in 2..4) and rejects anything else,
  including the per-GPU-Hadamard `TP8` checkpoints and checkpoints with
  unquantized layers (`skip_list`, e.g. Llama-3.3-70B, whose layer-0 `v_proj`
  is FP16 inside the fused `qkv_proj`). These fail at config parsing instead of
  with a weight-loading error.
- The checkpoints have no `quantization_config`; `get_config` maps their
  `quip_params` to `{"quant_method": "qtip", ...}` (4 lines, next to the
  analogous ModelOpt `hf_quant_config.json` fallback). No core files touched.
- Fused layers (`qkv_proj`, `gate_up_proj`): every logical matrix keeps its own
  `SU`/`SV`/codebook; parameters hold the shards back to back and the weight
  loader places them by `shard_id`.
- Decoding is reimplemented from the storage format in Triton. The reference
  CUDA kernels are GPL-3.0 and were not used.
  - <= 4 tokens: fused decode + GEMV (`_gemv_kernel`), split-K with atomics.
  - > 4 tokens: decode the matrix to FP16 (`_dequantize_kernel`) and use cuBLAS,
    the same strategy as the reference implementation for batch > 1.
- Hadamard transforms use `hadacore_transform` for the power-of-2 part and the
  known Hadamard matrices from compressed-tensors for the remaining factor.
  QTIP picks the factor as 4 x the odd part of the dimension; compressed-tensors
  ships identical matrices for all QTIP factors except 20 and 124, so dimensions
  needing those (e.g. Llama 2 13B, hidden 5120) are rejected with a clear error.
  The compressed-tensors `HadamardTransform` module (QuIP/SpinQuant-style
  transforms) is not reused: it is configured by a compressed-tensors
  `transform_config` that QTIP checkpoints do not have, and for non-power-of-2
  sizes it multiplies by a dense n x n matrix (14336 x 14336 for `down_proj`)
  instead of using the fast transform.
- Only the decode+matmul is a custom op (it branches on the token count);
  the elementwise work around it is left to torch.compile to fuse.

## Test Plan

```bash
pytest tests/kernels/quantization/test_qtip.py      # Triton decode vs PyTorch decode
pytest tests/quantization/test_qtip.py              # config rejection; e2e generation, fused and dequant paths
pre-commit run --files <changed files>
```

Regression suites covering the touched code paths (run on the branch and on
unmodified v0.32.0 to separate environment failures):
`tests/quantization/test_register_quantization_config.py`,
`tests/quantization/test_quantization_config_args.py`,
`tests/quantization/test_config_utils.py`, `tests/config/test_model_arch_config.py`,
`tests/test_config.py`, `tests/test_quantization_revision_pin.py`,
`tests/transformers_utils/`, `tests/kernels/quantization/test_hadacore.py`.

Out-of-tree validation against the reference implementation (not part of this PR):
- Decoded weights of every linear layer type of layer 0 are bit-identical to
  the reference implementation for 2/3/4 bits (21/21 matrices).
- Layer outputs match the reference implementation to ~1.6e-3 relative error
  (FP16 Hadamard transform; the reference implementation's own fused and
  unfused paths differ by ~1e-3).

## Test Result

- `tests/kernels/quantization/test_qtip.py`: 6 passed; `tests/quantization/test_qtip.py`: 5 passed
  (L40S; the kernel and generation tests also passed on A100).
- Regression suites: 639 passed, 5 skipped, 8 failed on this branch; the same
  639 / 5 / 8 on unmodified v0.32.0. The 8 failures are identical on both and
  all need gated `meta-llama/*` repos that the test machine cannot access.
- Perplexity (ctx 8192, same token windows as the reference `eval_ppl.py`):

| | Wikitext2 vLLM | reference | C4 vLLM | reference |
|---|---|---|---|---|
| QTIP 2-bit | 7.8192 | 7.8195 | 9.1987 | 9.1991 |
| QTIP 3-bit | 6.8035 | 6.8039 | 8.3138 | 8.3145 |
| QTIP 4-bit | 6.6066 | 6.6091 | 8.1279 | 8.1280 |

- Performance, L40S, `vllm serve` + `vllm bench serve`, concurrency 1,
  input 128 / output 512, Llama-3.1-8B-Instruct:

| | bits/weight | Wikitext2 PPL | TPOT (ms) | vs BF16 | TTFT (ms) |
|---|---|---|---|---|---|
| BF16 | 16 | 6.50 | 21.26 | 1.00x | 31 |
| AWQ W4 (Marlin) | 4.16 | 6.81 | 7.56 | 2.81x | 18 |
| QTIP 4-bit | 4 | 6.61 | 9.01 | 2.36x | 58 |
| QTIP 3-bit | 3 | 6.80 | 8.87 | 2.40x | 58 |
| QTIP 2-bit | 2 | 7.82 | 7.28 | 2.92x | 57 |

  Linear layers of one decoder layer, 1 token, torch.compile (us):

| | BF16 | QTIP 2-bit | QTIP 3-bit | QTIP 4-bit |
|---|---|---|---|---|
| A100 80GB | 286 | 261 | 397 | 344 |
| L40S | 589 | 145 | 177 | 183 |

  Decoding the trellis is compute-bound (on A100 the reference CUDA kernel
  is as fast at 4 bits as at 2 bits), so QTIP gains most on GPUs with low
  memory bandwidth relative to compute. The fused 2-bit kernel takes 17.7 us on
  a 4096x4096 matrix on A100 vs 12.6 us for the reference CUDA kernel.

  A100-SXM4 80GB, same workload, concurrency 1-128 (TPOT in ms, mean of 3 runs,
  std < 0.2 ms; speedup over BF16 in parentheses):

| concurrency | BF16 | AWQ W4 | QTIP 4-bit | QTIP 3-bit | QTIP 2-bit |
|---|---|---|---|---|---|
| 1 | 10.79 | 5.00 (2.16x) | 11.13 (0.97x) | 15.06 (0.72x) | 10.76 (1.00x) |
| 4 | 10.92 | 5.31 (2.06x) | 24.42 (0.45x) | 31.36 (0.35x) | 22.60 (0.48x) |
| 16 | 11.83 | 6.40 (1.85x) | 36.02 (0.33x) | 35.51 (0.33x) | 35.84 (0.33x) |
| 64 | 17.58 | 13.08 (1.34x) | 39.98 (0.44x) | 39.73 (0.44x) | 39.95 (0.44x) |
| 128 | 21.65 | 20.04 (1.08x) | 46.68 (0.46x) | 46.25 (0.47x) | 46.40 (0.47x) |

  With more than 4 tokens per step every weight matrix is decoded once per
  step (about 24 ms for the whole model on A100, independent of the bit
  width), so QTIP is 2-3x slower than BF16 at concurrency >= 16. At a 24 GB
  memory budget QTIP 2-bit holds 2.34x the KV cache tokens of BF16
  (AWQ: 2.22x; on H200 2.72x and 2.57x).

  H200 141GB, same workload (TPOT in ms, mean of 3 runs, std <= 0.32 ms):

| concurrency | BF16 | AWQ W4 | QTIP 4-bit | QTIP 3-bit | QTIP 2-bit |
|---|---|---|---|---|---|
| 1 | 5.04 | 3.96 (1.27x) | 7.13 (0.71x) | 9.51 (0.53x) | 7.46 (0.68x) |
| 4 | 5.05 | 4.02 (1.25x) | 15.62 (0.32x) | 20.15 (0.25x) | 15.62 (0.32x) |
| 16 | 5.28 | 4.33 (1.22x) | 19.52 (0.27x) | 18.40 (0.29x) | 19.66 (0.27x) |
| 64 | 6.75 | 6.89 (0.98x) | 21.32 (0.32x) | 20.16 (0.33x) | 21.47 (0.31x) |
| 128 | 8.61 | 8.81 (0.98x) | 23.46 (0.37x) | 22.20 (0.39x) | 23.30 (0.37x) |

  The 2-bit speedup at concurrency 1 goes from 2.92x (L40S, 0.86 TB/s) to
  1.00x (A100, 2.0 TB/s) to 0.68x (H200, 4.8 TB/s): BF16 scales with memory
  bandwidth, trellis decoding with compute. The per-step decode overhead at
  concurrency >= 16 is about 14 ms on H200. QTIP is for memory- or
  bandwidth-limited deployments, not for high-bandwidth datacenter GPUs.

## Limitations / follow-ups

- Tested with Llama-3.1-8B-Instruct 2/3/4-bit. The other published Llama 2
  7B/70B and Llama-3.1-405B 2-bit checkpoints use the same format and supported
  Hadamard factors (172, 28, 52) but were not run.
- No tensor parallelism; no `TP8` checkpoints; no 20/124 Hadamard factors
  (Llama 2 13B); no checkpoints with `skip_list` (Llama-3.1-70B YAQA,
  Llama-3.3-70B), which would need mixed QTIP/FP16 shards in fused layers.
- Steps with more than 4 tokens decode every weight matrix on each step, so
  high-concurrency throughput is below BF16 (same as the reference
  implementation's batch > 1 path). A fused decode + `tl.dot` kernel was
  prototyped: 1.5-1.7x faster than decode + cuBLAS at 8 tokens, 1.1-1.2x at 16,
  4x slower at 64 (A100), because every token block re-decodes the weights. Not
  included; a split-K, decode-once-per-tile design could be a follow-up.

## AI assistance

This change was developed with AI assistance (Claude). The submitter reviewed
every changed line, ran the tests and evaluations above, and can explain the
design end to end.
