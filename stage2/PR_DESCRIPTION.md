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
  L=16, V=2, 9-bit codebook, 16x16 tiles, K in 2..4) and rejects anything else
  (including the per-GPU-Hadamard `TP8` checkpoints).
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
- Only the decode+matmul is a custom op (it branches on the token count);
  the elementwise work around it is left to torch.compile to fuse.

## Test Plan

```bash
pytest tests/kernels/quantization/test_qtip.py      # Triton decode vs PyTorch decode
pytest tests/quantization/test_qtip.py              # e2e generation, fused and dequant paths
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

- `tests/kernels/quantization/test_qtip.py`: 6 passed; `tests/quantization/test_qtip.py`: 1 passed (A100).
- Regression suites: TODO
- Perplexity (ctx 8192, same token windows as the reference `eval_ppl.py`):

| | Wikitext2 vLLM | reference | C4 vLLM | reference |
|---|---|---|---|---|
| QTIP 2-bit | 7.8192 | 7.8195 | 9.1987 | 9.1991 |
| QTIP 3-bit | 6.8035 | 6.8039 | 8.3138 | 8.3145 |
| QTIP 4-bit | 6.6066 | 6.6091 | 8.1279 | 8.1280 |

- Performance: TODO (A100 serving sweep vs BF16 and AWQ-Marlin, L40S batch 1).
  Per-layer A100 numbers (torch.compile, 1 token): 2-bit Llama-3.1-8B decoder
  layer 262 us vs 286 us BF16; the fused 2-bit kernel reaches 17.7 us on a
  4096x4096 matrix vs 12.6 us for the reference CUDA kernel.

## Limitations / follow-ups

- No tensor parallelism; no `TP8` checkpoints; no 20/124 Hadamard factors.
- Steps with more than 4 tokens decode every weight matrix on each step, so
  high-concurrency throughput is below BF16 (same as the reference
  implementation's batch > 1 path). A fused decode+GEMM for medium batches is a
  natural follow-up.

## AI assistance

This change was developed with AI assistance (Claude). The submitter reviewed
every changed line, ran the tests and evaluations above, and can explain the
design end to end.
