"""Kernel design experiments for the batch-1 QTIP decode+GEMV (vLLM env).

A program owns RT tile rows and walks the input dimension TJ tiles at a time.
Each state's 16-bit window is read with two 16-bit loads (L1-resident). Flags:
  SMEM   look up the codebook with tl.gather from registers (shared memory)
         instead of a global load
  LOCAL  accumulate per thread over the loop and reduce once at the end,
         instead of a cross-lane reduction every step
  F16    multiply weights by activations in fp16 (accumulate in fp32)
Correctness is checked against qtip_reference on the same words.

    PYTHONPATH=$WORK/vllm-dev python stage2/kernel_lab.py
"""
import itertools
import os
import sys

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph

sys.path.insert(0, os.path.dirname(__file__))


@triton.jit
def _block_kernel(x_ptr, words_ptr, cb_ptr, y_ptr, m, k, tiles_per_split,
                  BITS: tl.constexpr, RT: tl.constexpr, TJ: tl.constexpr,
                  SMEM: tl.constexpr, LOCAL: tl.constexpr, F16: tl.constexpr):
    WORDS: tl.constexpr = 16 * BITS
    ti = tl.program_id(0) * RT + tl.arange(0, RT)[:, None, None, None]
    j_start = tl.program_id(1) * tiles_per_split
    tj = tl.arange(0, TJ)[None, :, None, None]
    r = tl.arange(0, 16)[None, None, :, None]
    p = tl.arange(0, 8)[None, None, None, :]
    pos = ((r % 8) * 16 + p * 2 + r // 8) * (2 * BITS)
    first = pos // 16
    nxt = (first + 1) % WORDS
    shift = (16 - pos % 16).to(tl.uint32)
    col = (p % 2) * 8 + p // 2 * 2
    n_t = k // 16
    if LOCAL:
        acc = tl.zeros([RT, TJ, 16, 8], dtype=tl.float32)
    else:
        acc = tl.zeros([RT, 16], dtype=tl.float32)
    cb = tl.load(cb_ptr + tl.arange(0, 512))
    for j0 in range(j_start, j_start + tiles_per_split, TJ):
        base = words_ptr + ((ti * n_t + j0 + tj) * WORDS).to(tl.int64)
        hi = tl.load(base + first).to(tl.uint32) & 0xFFFF
        lo = tl.load(base + nxt).to(tl.uint32) & 0xFFFF
        state = ((hi << 16) | lo) >> shift & 0xFFFF
        h = state * (state + 1)
        idx = ((h >> 6) & 511).to(tl.int32)
        if SMEM:
            e = tl.reshape(tl.gather(cb, tl.reshape(idx, [RT * TJ * 128]), 0),
                           [RT, TJ, 16, 8])
        else:
            e = tl.load(cb_ptr + idx)
        e = e.to(tl.uint32, bitcast=True)
        v0 = ((e ^ ((h >> 15) & 1) << 15) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v1 = (e >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        xp = x_ptr + (j0 + tj) * 16 + col
        xa = tl.load(xp)
        xb = tl.load(xp + 1)
        if F16:
            prod = (v0 * xa + v1 * xb).to(tl.float32)
        else:
            prod = v0.to(tl.float32) * xa.to(tl.float32) + v1.to(tl.float32) * xb.to(tl.float32)
        if LOCAL:
            acc += prod
        else:
            acc += tl.sum(tl.sum(prod, axis=3), axis=1)
    if LOCAL:
        out = tl.sum(tl.sum(acc, axis=3), axis=1)
    else:
        out = acc
    rows = (tl.program_id(0) * RT + tl.arange(0, RT))[:, None] * 16 + tl.arange(0, 16)[None, :]
    tl.atomic_add(y_ptr + rows, out, sem="relaxed")


@triton.jit
def _pair_kernel(x_ptr, words_ptr, cb_ptr, y_ptr, m, k, tiles_per_split,
                 BITS: tl.constexpr, RT: tl.constexpr, TJ: tl.constexpr,
                 SMEM: tl.constexpr, LOCAL: tl.constexpr, F16: tl.constexpr):
    """Rows r and r+8 of a tile are states t and t+1: for 2 and 4 bits both fit
    in the 32-bit window read for t, so one pair of word loads serves two states."""
    WORDS: tl.constexpr = 16 * BITS
    ti = tl.program_id(0) * RT + tl.arange(0, RT)[:, None, None, None, None]
    j_start = tl.program_id(1) * tiles_per_split
    tj = tl.arange(0, TJ)[None, :, None, None, None]
    d = tl.arange(0, 2)[None, None, :, None, None]
    r8 = tl.arange(0, 8)[None, None, None, :, None]
    p = tl.arange(0, 8)[None, None, None, None, :]
    pos = (r8 * 16 + p * 2) * (2 * BITS)
    first = pos // 16
    nxt = (first + 1) % WORDS
    shift = (16 - pos % 16 - 2 * BITS * d).to(tl.uint32)
    col = (p % 2) * 8 + p // 2 * 2
    n_t = k // 16
    acc = tl.zeros([RT, TJ, 2, 8, 8], dtype=tl.float32)
    cb = tl.load(cb_ptr + tl.arange(0, 512))
    for j0 in range(j_start, j_start + tiles_per_split, TJ):
        base = words_ptr + ((ti * n_t + j0 + tj) * WORDS).to(tl.int64)
        hi = tl.load(base + first).to(tl.uint32)
        lo = tl.load(base + nxt).to(tl.uint32)
        state = ((hi << 16) | lo) >> shift & 0xFFFF
        h = state * (state + 1)
        idx = ((h >> 6) & 511).to(tl.int32)
        if SMEM:
            e = tl.reshape(tl.gather(cb, tl.reshape(idx, [RT * TJ * 128]), 0),
                           [RT, TJ, 2, 8, 8])
        else:
            e = tl.load(cb_ptr + idx)
        e = e.to(tl.uint32, bitcast=True)
        v0 = ((e ^ ((h >> 15) & 1) << 15) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v1 = (e >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        xp = x_ptr + (j0 + tj) * 16 + col
        xa = tl.load(xp)
        xb = tl.load(xp + 1)
        if F16:
            acc += (v0 * xa + v1 * xb).to(tl.float32)
        else:
            acc += v0.to(tl.float32) * xa.to(tl.float32) + v1.to(tl.float32) * xb.to(tl.float32)
    out = tl.reshape(tl.sum(tl.sum(acc, axis=4), axis=1), [RT, 16])
    rows = (tl.program_id(0) * RT + tl.arange(0, RT))[:, None] * 16 + tl.arange(0, 16)[None, :]
    tl.atomic_add(y_ptr + rows, out, sem="relaxed")


def run_block(x, words, cb, m, RT, TJ, warps, sms, flags):
    flags = dict(flags)
    kernel = _pair_kernel if flags.pop("PAIR", False) else _block_kernel
    k = x.shape[1]
    steps = k // 16 // TJ
    row_blocks = m // 16 // RT
    splits = max(1, min(steps, 4 * sms // row_blocks))
    while steps % splits:
        splits -= 1
    y = torch.zeros(1, m, dtype=torch.float32, device=x.device)
    kernel[(row_blocks, splits)](x, words, cb, y, m, k, steps // splits * TJ,
                                        BITS=words.shape[1] // 16, RT=RT, TJ=TJ,
                                        num_warps=warps, **flags)
    return y


def main():
    import qtip_reference as ref
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(torch.cuda.get_device_name(), sms, "SMs")
    variants = {"local+smem": dict(SMEM=True, LOCAL=True, F16=False),
                "pair+smem (u16)": dict(SMEM=True, LOCAL=True, F16=False, PAIR=True),
                "pair+gl (u16)": dict(SMEM=False, LOCAL=True, F16=False, PAIR=True),
                "pair+smem+f16": dict(SMEM=True, LOCAL=True, F16=True, PAIR=True)}
    for bits, (m, k) in itertools.product((2, 4), [(4096, 4096), (14336, 4096), (1024, 4096)]):
        words = torch.randint(-(2**15), 2**15, (m // 16 * (k // 16), 16 * bits),
                              dtype=torch.int16, device="cuda")
        cb = torch.randn(512, 2, dtype=torch.float16, device="cuda")
        x = torch.randn(1, k, dtype=torch.float16, device="cuda")
        W = ref.codebook(cb)[ref.states(words.view(m // 16, k // 16, -1), bits)]
        row, col = ref.state_positions(words.device)
        tiles = W.new_empty(m // 16, k // 16, 16, 16)
        tiles[..., row, col] = W[..., 0]
        tiles[..., row, col + 1] = W[..., 1]
        want = x.float() @ tiles.permute(0, 2, 1, 3).reshape(m, k).float().T
        for name, flags in variants.items():
            best = None
            for RT, TJ, warps in itertools.product((1, 2, 4), (2, 4, 8), (2, 4, 8)):
                try:
                    w = words.view(torch.uint16) if flags.get("PAIR") else words
                    fn = lambda: run_block(x, w, cb.view(torch.int32), m, RT, TJ,  # noqa: E731
                                           warps, sms, flags)
                    err = ((fn() - want).norm() / want.norm()).item()
                    t = do_bench_cudagraph(fn, rep=100) * 1e3
                except Exception as e:  # noqa: BLE001
                    print(f"  {name} RT={RT} TJ={TJ} warps={warps} failed: "
                          f"{type(e).__name__}: {str(e)[:120]}")
                    continue
                if best is None or t < best[0]:
                    best = (t, RT, TJ, warps, err)
            t, RT, TJ, warps, err = best
            gbps = m * k * bits / 8 / (t * 1e-6) / 1e9
            print(f"bits={bits} {m:5d}x{k} {name:15s} {t:6.1f} us {gbps:5.0f} GB/s "
                  f"(RT={RT} TJ={TJ} warps={warps}, rel_err {err:.1e})", flush=True)


if __name__ == "__main__":
    main()
