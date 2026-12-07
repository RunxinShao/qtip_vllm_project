"""Launch-config sweep for the integrated QTIP kernels (vllm-dev branch).

For the fused decode+GEMM kernel: every (rows per program RT, tiles per step TJ,
num_warps) at M = 1, 2, 4, 8 tokens. For the dequantize kernel: TJ and warps.
Prints the best config per (bits, shape, M) so a launch heuristic can be chosen.

    PYTHONPATH=$WORK/vllm-dev python stage2/tune_kernels.py
"""
import itertools

import torch
from triton.testing import do_bench_cudagraph

from vllm.model_executor.layers.quantization.utils import qtip_utils as qu
from vllm.triton_utils import triton

SHAPES = [(4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336)]
SMS = torch.cuda.get_device_properties(0).multi_processor_count


def gemm(x, words, cb, m, RT, TJ, warps, waves):
    M, k = x.shape
    block_m = triton.next_power_of_2(M)
    steps = k // 16 // TJ
    row_blocks = m // 16 // RT
    splits = max(1, min(steps, waves * SMS // row_blocks))
    while steps % splits:
        splits -= 1
    y = torch.zeros(M, m, dtype=torch.float32, device=x.device)
    qu._gemm_kernel[(row_blocks, splits)](x, words, cb, y, M, m, k, steps // splits * TJ,
                                          BITS=words.shape[1] // 16, RT=RT, TJ=TJ,
                                          BLOCK_M=block_m, num_warps=warps)
    return y


def main():
    print(torch.cuda.get_device_name(), SMS, "SMs", flush=True)
    for bits, (m, k) in itertools.product((2, 3, 4), SHAPES):
        words = torch.randint(-(2**15), 2**15, (m // 16 * (k // 16), 16 * bits),
                              dtype=torch.int16, device="cuda").view(torch.uint16)
        cb = torch.randn(512, 2, dtype=torch.float16, device="cuda")
        cbi = cb.view(torch.int32)
        want_w = qu.dequantize(words, cb, m, k).float()
        for M in (1, 2, 4, 8):
            x = torch.randn(M, k, dtype=torch.float16, device="cuda")
            want = x.float() @ want_w.T
            best = None
            for RT, TJ, warps, waves in itertools.product((1, 2, 4), (1, 2, 4, 8),
                                                          (4,), (4,)):
                if RT * TJ * triton.next_power_of_2(M) > 32:
                    continue
                try:
                    fn = lambda: gemm(x, words, cbi, m, RT, TJ, warps, waves)  # noqa: E731
                    err = ((fn() - want).norm() / want.norm()).item()
                    assert err < 1e-3, err
                    t = do_bench_cudagraph(fn, rep=50) * 1e3
                except Exception as e:  # noqa: BLE001
                    print(f"   fail RT={RT} TJ={TJ} w={warps}: {type(e).__name__} {str(e)[:80]}")
                    continue
                if best is None or t < best[0]:
                    best = (t, RT, TJ, warps, waves)
            t, RT, TJ, warps, waves = best
            print(f"gemm bits={bits} {m:5d}x{k:<5d} M={M}: {t:6.1f} us "
                  f"RT={RT} TJ={TJ} warps={warps} waves={waves}", flush=True)
        best = None
        for TJ, warps in itertools.product((1, 2, 4, 8), (4, 8)):
            out = torch.empty(m, k, dtype=torch.float16, device="cuda")
            fn = lambda: qu._dequantize_kernel[(m // 16, k // 16 // TJ)](  # noqa: E731
                words, cbi, out, k, BITS=bits, TJ=TJ, num_warps=warps)
            try:
                t = do_bench_cudagraph(fn, rep=50) * 1e3
            except Exception as e:  # noqa: BLE001
                print(f"   fail dequant TJ={TJ} w={warps}: {type(e).__name__} {str(e)[:80]}")
                continue
            if best is None or t < best[0]:
                best = (t, TJ, warps)
        print(f"dequant bits={bits} {m:5d}x{k:<5d}: {best[0]:6.1f} us TJ={best[1]} "
              f"warps={best[2]}", flush=True)


if __name__ == "__main__":
    main()
