"""Batch-1 latency of the official QTIP CUDA kernel (decompress_matvec), the
upper bound our Triton kernel is compared with. Runs in the QTIP env (env B):

    PYTHONPATH=$QTIP_REPO python stage2/bench_official_kernel.py
"""
import torch
from triton.testing import do_bench_cudagraph

import lib.codebook  # noqa: F401  (registers torch.ops.quip_lib.decompress_matvec_qtip_*)

SHAPES = [(4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336)]

print(torch.cuda.get_device_name())
for bits in (2, 3, 4):
    for m, k in SHAPES:
        op = getattr(torch.ops.quip_lib, f"decompress_matvec_qtip_{m}_1_{k}_{bits}")
        trellis = torch.randint(-(2**15), 2**15, (m // 16 * (k // 16), 16 * bits),
                                dtype=torch.int16, device="cuda")
        x = torch.randn(1, k, dtype=torch.float16, device="cuda")
        tlut = torch.randn(512, 2, dtype=torch.float16, device="cuda")
        with torch.cuda.stream(torch.cuda.Stream()):
            t = do_bench_cudagraph(lambda: op(trellis, x, tlut), rep=200) * 1e3
        gbps = m * k * bits / 8 / (t * 1e-6) / 1e9
        print(f"official bits={bits} {m}x{k}: {t:7.1f} us  {gbps:6.0f} GB/s", flush=True)
