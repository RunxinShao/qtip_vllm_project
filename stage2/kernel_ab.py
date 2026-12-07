"""A/B: why is the integrated gemm kernel slower than the lab kernel at M = 1?

    PYTHONPATH=$WORK/vllm-dev python stage2/kernel_ab.py
"""
import os
import sys

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph

sys.path.insert(0, os.path.dirname(__file__))
import kernel_lab as lab  # noqa: E402
from vllm.model_executor.layers.quantization.utils import qtip_utils as qu  # noqa: E402


@triton.jit
def _gemm1_kernel(x_ptr, words_ptr, codebook_ptr, y_ptr, k, tiles_per_split,
                  BITS: tl.constexpr, RT: tl.constexpr, TJ: tl.constexpr):
    """The integrated kernel with the batch dimension removed (M = 1 only)."""
    row_tile = tl.program_id(0) * RT + tl.arange(0, RT)[:, None, None, None, None]
    j_start = tl.program_id(1) * tiles_per_split
    tj = tl.arange(0, TJ)[None, :, None, None, None]
    p = tl.arange(0, 8)[None, None, None, None, :]
    x_ptrs = x_ptr + tj * 16 + qu._pair_column(p)
    first, nxt, shift = qu._windows(BITS)
    codebook = tl.load(codebook_ptr + tl.arange(0, 512))
    acc = tl.zeros([RT, TJ, 2, 8, 8], dtype=tl.float32)
    for j0 in range(j_start, j_start + tiles_per_split, TJ):
        tile = (row_tile * (k // 16) + j0 + tj) * (16 * BITS)
        v0, v1 = qu._decode(words_ptr + tile.to(tl.int64), first, nxt, shift, codebook)
        xa = tl.load(x_ptrs + j0 * 16)
        xb = tl.load(x_ptrs + j0 * 16 + 1)
        acc += v0.to(tl.float32) * xa.to(tl.float32) + v1.to(tl.float32) * xb.to(tl.float32)
    out = tl.reshape(tl.sum(tl.sum(acc, axis=4), axis=1), [RT * 16])
    rows = tl.program_id(0) * RT * 16 + tl.arange(0, RT * 16)
    tl.atomic_add(y_ptr + rows, out, sem="relaxed")


def launch(kernel_name, x, words, cb, m, RT=4, TJ=4, waves=4):
    M, k = x.shape
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    steps = k // 16 // TJ
    row_blocks = m // 16 // RT
    splits = max(1, min(steps, waves * sms // row_blocks))
    while steps % splits:
        splits -= 1
    y = torch.zeros(M, m, dtype=torch.float32, device=x.device)
    bits = words.shape[1] // 16
    if kernel_name == "integrated":
        qu._gemm_kernel[(row_blocks, splits)](x, words, cb, y, M, m, k, steps // splits * TJ,
                                              BITS=bits, RT=RT, TJ=TJ, BLOCK_M=1)
    elif kernel_name == "integrated-noM":
        _gemm1_kernel[(row_blocks, splits)](x, words, cb, y, k, steps // splits * TJ,
                                            BITS=bits, RT=RT, TJ=TJ)
    else:
        lab._pair_kernel[(row_blocks, splits)](x, words, cb, y, m, k, steps // splits * TJ,
                                               BITS=bits, RT=RT, TJ=TJ, SMEM=True,
                                               LOCAL=True, F16=False)
    return y


def main():
    print(torch.cuda.get_device_name())
    for bits in (2, 4):
        for m, k in [(4096, 4096), (14336, 4096)]:
            words = torch.randint(-(2**15), 2**15, (m // 16 * (k // 16), 16 * bits),
                                  dtype=torch.int16, device="cuda").view(torch.uint16)
            cb = torch.randn(512, 2, dtype=torch.float16, device="cuda").view(torch.int32)
            x = torch.randn(1, k, dtype=torch.float16, device="cuda")
            ref = launch("lab", x, words, cb, m)
            for name in ("lab", "integrated", "integrated-noM"):
                for RT, TJ in ((4, 4), (4, 8), (2, 8)):
                    fn = lambda: launch(name, x, words, cb, m, RT, TJ)  # noqa: E731
                    err = ((fn() - ref).norm() / ref.norm()).item()
                    t = do_bench_cudagraph(fn, rep=100) * 1e3
                    print(f"bits={bits} {m}x{k} {name:15s} RT={RT} TJ={TJ}: {t:6.1f} us "
                          f"(diff vs lab {err:.0e})", flush=True)


if __name__ == "__main__" and os.environ.get("AB_MODE") != "dot":
    main()


@triton.jit
def _gemm_dot_kernel(x_ptr, words_ptr, codebook_ptr, y_ptr, M, m, k, tiles_per_split,
                     BITS: tl.constexpr, RT: tl.constexpr, TJ: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    """Medium batches: decode RT x TJ tiles once into a [16RT, 16TJ] fp16 block
    and multiply it with BLOCK_N tokens on tensor cores."""
    row_tile = tl.program_id(0) * RT + tl.arange(0, RT)[:, None, None, None, None]
    j_start = tl.program_id(1) * tiles_per_split
    n = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    tj = tl.arange(0, TJ)[None, :, None, None, None]
    c = tl.arange(0, 16)
    col = tl.reshape(tl.arange(0, TJ)[:, None] * 16 + (c // 2 % 2) * 8 + c // 4 * 2 + c % 2,
                     [TJ * 16])
    x_ptrs = x_ptr + n[None, :].to(tl.int64) * k + col[:, None]
    first, nxt, shift = qu._windows(BITS)
    codebook = tl.load(codebook_ptr + tl.arange(0, 512))
    acc = tl.zeros([RT * 16, BLOCK_N], dtype=tl.float32)
    for j0 in range(j_start, j_start + tiles_per_split, TJ):
        tile = (row_tile * (k // 16) + j0 + tj) * (16 * BITS)
        v0, v1 = qu._decode(words_ptr + tile.to(tl.int64), first, nxt, shift, codebook)
        w = tl.permute(tl.join(v0, v1), [0, 2, 3, 1, 4, 5])
        w = tl.reshape(w, [RT * 16, TJ * 16])
        xt = tl.load(x_ptrs + j0 * 16, mask=n[None, :] < M, other=0.0)
        acc += tl.dot(w, xt)
    rows = tl.program_id(0) * RT * 16 + tl.arange(0, RT * 16)
    tl.atomic_add(y_ptr + n[None, :].to(tl.int64) * m + rows[:, None], acc,
                  mask=n[None, :] < M, sem="relaxed")


def launch_dot(x, words, cb, m, RT, TJ, BN, warps, waves=4):
    M, k = x.shape
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    steps = k // 16 // TJ
    row_blocks = m // 16 // RT
    nb = triton.cdiv(M, BN)
    splits = max(1, min(steps, waves * sms // (row_blocks * nb)))
    while steps % splits:
        splits -= 1
    y = torch.zeros(M, m, dtype=torch.float32, device=x.device)
    _gemm_dot_kernel[(row_blocks, splits, nb)](x, words, cb, y, M, m, k, steps // splits * TJ,
                                               BITS=words.shape[1] // 16, RT=RT, TJ=TJ,
                                               BLOCK_N=BN, num_warps=warps)
    return y


def medium_batch():
    import itertools
    print("== medium batch: fused decode + tl.dot vs dequantize + cuBLAS", flush=True)
    for bits in (2, 4):
        for m, k in [(4096, 4096), (14336, 4096)]:
            words = torch.randint(-(2**15), 2**15, (m // 16 * (k // 16), 16 * bits),
                                  dtype=torch.int16, device="cuda").view(torch.uint16)
            cb16 = torch.randn(512, 2, dtype=torch.float16, device="cuda")
            cb = cb16.view(torch.int32)
            W = qu.dequantize(words, cb16, m, k)
            for M in (8, 16, 64):
                x = torch.randn(M, k, dtype=torch.float16, device="cuda")
                want = x.float() @ W.float().T
                t_deq = do_bench_cudagraph(lambda: x @ qu.dequantize(words, cb16, m, k).T,
                                           rep=100) * 1e3
                best = None
                for RT, TJ, BN, warps in itertools.product((1, 2), (1, 2, 4), (16, 32, 64), (4, 8)):
                    if BN < M and BN < 64:
                        continue
                    try:
                        fn = lambda: launch_dot(x, words, cb, m, RT, TJ, BN, warps)  # noqa: E731
                        err = ((fn() - want).norm() / want.norm()).item()
                        assert err < 1e-3, err
                        t = do_bench_cudagraph(fn, rep=50) * 1e3
                    except Exception as e:  # noqa: BLE001
                        print(f"   fail RT={RT} TJ={TJ} BN={BN} w={warps}: {type(e).__name__} "
                              f"{str(e)[:100]}", flush=True)
                        continue
                    if best is None or t < best[0]:
                        best = (t, RT, TJ, BN, warps)
                if best is None:
                    print(f"bits={bits} {m}x{k} M={M}: dequant+cuBLAS {t_deq:6.1f} us, dot: all failed")
                    continue
                t, RT, TJ, BN, warps = best
                print(f"bits={bits} {m}x{k} M={M}: dequant+cuBLAS {t_deq:6.1f} us | fused dot "
                      f"{t:6.1f} us (RT={RT} TJ={TJ} BN={BN} w={warps}) -> {t_deq / t:.2f}x",
                      flush=True)


if __name__ == "__main__" and os.environ.get("AB_MODE") == "dot":
    medium_batch()
