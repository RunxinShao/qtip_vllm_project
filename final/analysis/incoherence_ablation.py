"""Ablation of QTIP's two ingredients on a synthetic weight matrix (numpy, CPU, ~1 minute).

LLM weight matrices are heavy-tailed and have input channels of very different scale. We build
such a matrix (Student-t entries, df = 4, times log-normal column scales), then quantize it at
2 bits/weight with two quantizers, before and after rotation:

                       raw matrix              after randomized Hadamard rotation
    scalar quantizer   Lloyd-Max on W           Lloyd-Max on H_m S_m W S_k H_k^T
    bitshift trellis   trellis (L = 12) on W    trellis (L = 12) on the rotated W

Each quantizer is used in two variants: "fitted" to the matrix it quantizes (Lloyd-Max levels on
its entries; trellis codebook trained on 128 of its sequences), and "fixed", designed once for a
unit Gaussian source and used for every matrix, as QTIP does with its hashed HYB code. Each matrix
is normalized to unit RMS first. Error is the relative squared Frobenius error
||W_hat - W||^2 / ||W||^2, which a rotation does not change, so all eight numbers are directly
comparable. Trellis training uses random initialization and subsets, so repeated runs with other
seeds move the trellis numbers by a few percent. This uses synthetic data, not real Llama weights.

Usage: python final/analysis/incoherence_ablation.py   (writes out/incoherence_ablation.json)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tcq_demo import T, train_trellis, viterbi  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
M = K = 512
L, BITS = 12, 2


def hadamard(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def lloyd_max(x, k, iters=50):
    levels = np.quantile(x, (np.arange(1 << k) + 0.5) / (1 << k))
    for _ in range(iters):
        edges = (levels[1:] + levels[:-1]) / 2
        idx = np.searchsorted(edges, x)
        levels = np.array([x[idx == i].mean() if np.any(idx == i) else levels[i]
                           for i in range(levels.size)])
    edges = (levels[1:] + levels[:-1]) / 2
    return levels[np.searchsorted(edges, x)]


def fit_trellis(seqs, rng, n_train=128, iters=6):
    codebook = rng.standard_normal(1 << L) * seqs.std()
    train = seqs[rng.choice(len(seqs), n_train, replace=False)]
    for _ in range(iters):
        _, states = viterbi(train, codebook, BITS)
        sums = np.bincount(states.ravel(), weights=train.ravel(), minlength=codebook.size)
        counts = np.bincount(states.ravel(), minlength=codebook.size)
        codebook[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return codebook


def apply_trellis(seqs, codebook, chunk=128):
    return np.concatenate([viterbi(seqs[i:i + chunk], codebook, BITS)[0]
                           for i in range(0, len(seqs), chunk)])


def apply_levels(x, levels):
    edges = (levels[1:] + levels[:-1]) / 2
    return levels[np.searchsorted(edges, x)]


def main():
    rng = np.random.default_rng(0)
    col_scale = np.exp(0.6 * rng.standard_normal(K))
    W = rng.standard_t(df=4, size=(M, K)) * col_scale[None, :]
    Hm, Hk = hadamard(M), hadamard(K)
    sm, sk = rng.choice([-1.0, 1.0], M), rng.choice([-1.0, 1.0], K)
    W_rot = Hm @ (sm[:, None] * W * sk[None, :]) @ Hk.T

    # Quantizers designed once for a unit Gaussian source ("fixed").
    gauss_levels = np.unique(lloyd_max(rng.standard_normal(400_000), BITS))
    gauss_codebook = train_trellis(L, BITS, rng)

    result = {"shape": [M, K], "bits": BITS, "L": L, "data": "Student-t(df=4) x log-normal(0.6) column scales",
              "max_over_std": {}, "relative_error": {}}
    for name, mat in (("raw", W), ("rotated", W_rot)):
        x = mat / np.sqrt(np.mean(mat ** 2))
        result["max_over_std"][name] = float(np.abs(x).max() / x.std())
        flat, seqs = x.ravel(), x.reshape(-1, T)
        variants = {
            "scalar_fitted": lloyd_max(flat, BITS),
            "scalar_fixed": apply_levels(flat, gauss_levels),
            "trellis_fitted": apply_trellis(seqs, fit_trellis(seqs, rng)).ravel(),
            "trellis_fixed": apply_trellis(seqs, gauss_codebook).ravel(),
        }
        for qname, q in variants.items():
            err = float(np.sum((q - flat) ** 2) / np.sum(flat ** 2))
            result["relative_error"][f"{qname}_{name}"] = err
            print(f"{qname:15s} {name:8s} relative error {err:.4f}")
    print("max/std:", {k: round(v, 1) for k, v in result["max_over_std"].items()})
    OUT.mkdir(exist_ok=True)
    (OUT / "incoherence_ablation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
