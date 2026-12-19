# The QTIP implementation in vLLM (the code behind every QTIP number)

`0001-Quantization-Add-QTIP-HYB-code-weight-only-quantization.patch` is commit
[`47ebd7b`](https://github.com/RunxinShao/vllm/commit/47ebd7b91d92d5139c31f915b01dda3a0f2d5296) of the
[`qtip` branch of our vLLM fork](https://github.com/RunxinShao/vllm/tree/qtip), exported with
`git format-patch`. It is one commit on top of the vLLM `v0.32.0` tag: 8 files, 520 lines added, 1 removed.
It is stored here so the implementation can be read in this repository even without opening the fork.
Like vLLM, it is Apache-2.0; it contains no code from the GPL-licensed reference implementation.

| File in the patch | What it does | Report section |
|---|---|---|
| `vllm/model_executor/layers/quantization/qtip.py` | `QTIPConfig` (checkpoint detection and validation), `QTIPLinearMethod` (parameters, fused-shard loading, post-processing, `apply()`), Hadamard transforms (`_hadamard_factor`, `_hadamard`), the `torch.ops.vllm.qtip_gemm` custom op | 4.1–4.3 |
| `vllm/model_executor/layers/quantization/utils/qtip_utils.py` | `repack_trellis` (load-time layout conversion) and the Triton kernels: fused decode + GEMV (`_gemv_kernel`, at most 4 tokens per step) and decode to FP16 (`_dequantize_kernel`, then cuBLAS) | 4.1, 4.2 |
| `vllm/transformers_utils/config.py` | maps a checkpoint's `quip_params` to `quant_method: "qtip"` | 4.1 |
| `vllm/model_executor/layers/quantization/__init__.py` | registers the method | 4.1 |
| `tests/kernels/quantization/test_qtip.py`, `tests/quantization/test_qtip.py` | kernel tests against a PyTorch decoder; config and end-to-end tests | 5 |
| `docs/features/quantization/qtip.md`, `README.md` | user documentation | – |

## Apply it

```bash
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout v0.32.0
git am /path/to/qtip_vllm_project/vllm_patch/0001-Quantization-Add-QTIP-HYB-code-weight-only-quantization.patch
VLLM_USE_PRECOMPILED=1 pip install -e .        # the patch is Python + Triton only; no CUDA build needed
vllm serve relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit
```

On the cluster we did the equivalent without compiling: `stage2/setup_dev_tree.sh` copies the installed
v0.32.0 wheel and the branch's Python files are synced over it (the rented-GPU runner `final/cloud/run_all.sh`
does the same, step "overlay").

The branch requires a GPU with compute capability 8.0 or higher.
