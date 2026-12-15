"""Why a trellis? A small numpy experiment behind QTIP's core idea (no GPU, ~1 minute).

QTIP stores each weight with k bits, but decodes it from a sliding window of L bits (a
"bitshift trellis"): the state after t steps is the last L bits of the stream, and the weight
is codebook[state]. Choosing the bit stream with the Viterbi algorithm lets the quantizer
pick among 2^L reconstruction values per weight while paying only k bits per weight.

This script measures the mean squared error of that scheme on i.i.d. Gaussian data (what the
Hadamard rotation makes the weights look like) for k = 2 bits and growing L, and compares it
with the best scalar quantizer at the same rate (Lloyd-Max) and the rate-distortion bound
D(R) = 2^(-2R). Simplifications versus QTIP: one weight per state (V = 1, QTIP uses V = 2),
a free start state instead of tail-biting, and a codebook trained by Lloyd-style updates on
separate training sequences instead of QTIP's HYB lookup table.

Usage: python final/analysis/tcq_demo.py   (writes out/tcq_demo.json)
"""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
T = 256                       # weights per sequence (QTIP encodes a 16x16 tile = 256 weights)


def viterbi(x, codebook, k):
    """Best bitshift-trellis path for each row of x. Returns reconstructions and state paths."""
    n, t_len = x.shape
    n_states = codebook.size
    low = n_states >> k                       # states sharing the same high-order history
    cost = (x[:, :1] - codebook[None, :]) ** 2  # free start state
    back = np.empty((t_len, n, low), dtype=np.uint8)
    for t in range(1, t_len):
        # predecessors of state s are (s >> k) + j * low, j = 0 .. 2^k - 1
        c = cost.reshape(n, 1 << k, low)
        back[t] = c.argmin(axis=1)
        best = c.min(axis=1)                  # (n, low), indexed by s >> k
        cost = np.repeat(best, 1 << k, axis=1) + (x[:, t:t + 1] - codebook[None, :]) ** 2
    states = np.empty((n, t_len), dtype=np.int64)
    states[:, -1] = cost.argmin(axis=1)
    for t in range(t_len - 1, 0, -1):
        h = states[:, t] >> k
        states[:, t - 1] = h + back[t, np.arange(n), h].astype(np.int64) * low
    return codebook[states], states


def train_trellis(L, k, rng, n_train=96, iters=6):
    codebook = rng.standard_normal(1 << L)
    x = rng.standard_normal((n_train, T))
    for _ in range(iters):
        _, states = viterbi(x, codebook, k)
        sums = np.bincount(states.ravel(), weights=x.ravel(), minlength=codebook.size)
        counts = np.bincount(states.ravel(), minlength=codebook.size)
        used = counts > 0
        codebook[used] = sums[used] / counts[used]
    return codebook


def lloyd_max(k, rng, n=400_000, iters=60):
    x = rng.standard_normal(n)
    levels = np.quantile(x, (np.arange(1 << k) + 0.5) / (1 << k))
    for _ in range(iters):
        idx = np.abs(x[:, None] - levels[None, :]).argmin(axis=1)
        levels = np.array([x[idx == i].mean() for i in range(levels.size)])
    test = rng.standard_normal(n)
    idx = np.abs(test[:, None] - levels[None, :]).argmin(axis=1)
    return float(np.mean((test - levels[idx]) ** 2))


def main():
    rng = np.random.default_rng(0)
    k = 2
    results = {"k": k, "T": T, "rate_distortion_bound": 2.0 ** (-2 * k),
               "lloyd_max": lloyd_max(k, rng), "trellis": []}
    test = rng.standard_normal((128, T))
    for L in (2, 4, 6, 8, 10, 12, 14):
        codebook = train_trellis(L, k, rng)
        recon, _ = viterbi(test, codebook, k)
        mse = float(np.mean((test - recon) ** 2))
        # a free start state costs L - k extra bits per sequence
        rate = k + (L - k) / T
        results["trellis"].append({"L": L, "mse": mse, "rate_bits": rate})
        print(f"L={L:2d}  MSE {mse:.4f}  ({rate:.3f} bits/weight)")
    print(f"Lloyd-Max scalar, {k} bits: {results['lloyd_max']:.4f}   "
          f"D(R) bound: {results['rate_distortion_bound']:.4f}")
    OUT.mkdir(exist_ok=True)
    (OUT / "tcq_demo.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
