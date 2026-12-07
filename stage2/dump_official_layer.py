"""Dump ground truth from the official QTIP code for one decoder layer.

Runs in the QTIP environment (env B) with the official repo on PYTHONPATH:
    PYTHONPATH=$QTIP_REPO python stage2/dump_official_layer.py --model $M_QTIP2 --out ref_2bit.pt

For each projection of layer --layer it saves
    W    the decoded weight Ŵ (official get_hatW_kernel, fp16, [out, in])
    x    a fixed random input batch [16, in] (bf16)
    y1   official QuantizedLinear output for x[:1]  (fused batch-1 CUDA kernel)
    y16  official QuantizedLinear output for x      (decode-then-GEMM path)
plus the 28x28 Hadamard factor the official code uses for 14336-wide layers.
"""
import argparse
import json
import os

import torch
from safetensors import safe_open

from lib.linear import QuantizedLinear
from lib.utils.matmul_had import get_hadK

PROJS = {
    "self_attn.q_proj": ("hidden_size", "hidden_size"),
    "self_attn.k_proj": ("hidden_size", "kv"),
    "self_attn.v_proj": ("hidden_size", "kv"),
    "self_attn.o_proj": ("hidden_size", "hidden_size"),
    "mlp.gate_proj": ("hidden_size", "intermediate_size"),
    "mlp.up_proj": ("hidden_size", "intermediate_size"),
    "mlp.down_proj": ("intermediate_size", "hidden_size"),
}


def open_tensors(model_dir):
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        files = sorted(set(json.load(open(index))["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    handles = [safe_open(os.path.join(model_dir, f), "pt") for f in files]

    def get(name):
        for h in handles:
            if name in h.keys():
                return h.get_tensor(name)
        raise KeyError(name)

    return get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    qp = cfg["quip_params"]
    dims = {
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "kv": cfg["hidden_size"] // cfg["num_attention_heads"] * cfg["num_key_value_heads"],
    }
    get = open_tensors(args.model)
    torch.manual_seed(0)
    out = {"quip_params": qp, "had28": get_hadK(14336)[0]}

    for proj, (in_key, out_key) in PROJS.items():
        n, m = dims[in_key], dims[out_key]
        prefix = f"model.layers.{args.layer}.{proj}"
        ql = QuantizedLinear(n, m, qp["td_x"], qp["td_y"], qp["L"], qp["K"], qp["V"],
                             qp["tlut_bits"], qp["decode_mode"], dtype=torch.bfloat16)
        sd = {k: get(f"{prefix}.{k}") for k in ("trellis", "SU", "SV", "tlut")}
        missing, unexpected = ql.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"rcp", "tp_rank"}, (missing, unexpected)
        ql = ql.cuda()
        assert ql.has_kernel

        x = torch.randn(16, n, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            y16 = ql(x)            # first call also builds the codebook object
            y1 = ql(x[:1])
            W = ql.codebook_class.get_hatW_kernel(ql.trellis, m, n)
        out[proj] = {"W": W.cpu(), "x": x.cpu(), "y1": y1.cpu(), "y16": y16.cpu()}
        print(proj, tuple(W.shape), W.dtype, "y16", tuple(y16.shape), y16.dtype)

    torch.save(out, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
