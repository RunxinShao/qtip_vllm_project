"""Levels 1-2: compare qtip_reference.py with the official dumps.

    python stage2/check_reference.py --model $M_QTIP2 --ref $WORK/stage2/ref_2bit.pt

Level 1: decoded weight Ŵ must be bit-identical to the official one.
Level 2: layer output vs official QuantizedLinear, relative error < 1e-3.
"""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
import qtip_reference as ref  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()

    data = torch.load(args.ref)
    K = data["quip_params"]["K"]
    index = os.path.join(args.model, "model.safetensors.index.json")
    files = (sorted(set(json.load(open(index))["weight_map"].values()))
             if os.path.exists(index) else ["model.safetensors"])
    handles = [safe_open(os.path.join(args.model, f), "pt", device="cuda") for f in files]
    get = lambda n: next(h.get_tensor(n) for h in handles if n in h.keys())  # noqa: E731
    had28 = data["had28"].cuda()
    from compressed_tensors.transform.utils.hadamard import _fetch_hadamard_divisor
    ct28 = _fetch_hadamard_divisor(14336, torch.float32)
    q28 = data["had28"].float()
    for name, cand in {"same": ct28, "transposed": ct28.T}.items():
        print(f"compressed-tensors 28x28 vs QTIP ({name}): equal={torch.equal(cand, q28)}")
    print("QTIP had28 rows as +/-:")
    for row in q28.int().tolist():
        print("".join("+" if v > 0 else "-" for v in row))

    ok = True
    for proj, d in data.items():
        if not isinstance(d, dict) or "W" not in d:
            continue
        p = f"model.layers.{args.layer}.{proj}"
        t = {k: get(f"{p}.{k}") for k in ("trellis", "SU", "SV", "tlut")}
        m, k = t["SV"].numel(), t["SU"].numel()
        W = ref.dequantize(t["trellis"], t["tlut"].half(), m, k, K)
        exact = torch.equal(W.cpu(), d["W"])
        had_in = had28 if k % 28 == 0 else None
        had_out = had28 if m % 28 == 0 else None
        x = d["x"].cuda()
        y = ref.linear(x, t["trellis"], t["SU"], t["SV"], t["tlut"], K, had_in, had_out)
        e16 = rel(y, d["y16"].cuda())
        e1 = rel(y[:1], d["y1"].cuda())
        ok &= exact and e16 < 1e-3 and e1 < 1e-2
        print(f"{proj:18s} {m:5d}x{k:<5d} W bit-exact={exact}  "
              f"rel_err vs official: bs16 {e16:.2e}  bs1(fused kernel) {e1:.2e}")
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
