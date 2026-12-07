"""Level 2 inside vLLM: run layer 0's QTIP linear layers of the loaded model on the
official dump inputs and compare with the official outputs; then generate.

    VLLM_ALLOW_INSECURE_SERIALIZATION=1 PYTHONPATH=$WORK/vllm-dev \
        python stage2/debug_vllm_layer.py --model $M_QTIP2 --ref $WORK/stage2/ref_2bit.pt
"""
import argparse
import os

import torch
from vllm import LLM, SamplingParams

FUSED = {"self_attn.q_proj": ("self_attn.qkv_proj", 0), "self_attn.k_proj": ("self_attn.qkv_proj", 1),
         "self_attn.v_proj": ("self_attn.qkv_proj", 2), "self_attn.o_proj": ("self_attn.o_proj", 0),
         "mlp.gate_proj": ("mlp.gate_up_proj", 0), "mlp.up_proj": ("mlp.gate_up_proj", 1),
         "mlp.down_proj": ("mlp.down_proj", 0)}


def compare(ref_path):
    def run(model):
        ref = torch.load(ref_path)
        layer0 = model.model.layers[0]
        out = {}
        for proj, (vname, shard) in FUSED.items():
            mod = layer0.get_submodule(vname)
            d = ref[proj]
            for M in (1, 16):
                x = d["x"][:M].cuda()
                y = mod.quant_method.apply(mod, x)
                start = sum(mod.qtip_out_sizes[:shard])
                y = y[:, start:start + mod.qtip_out_sizes[shard]].float().cpu()
                want = d["y1" if M == 1 else "y16"].float()
                out[f"{proj} M={M}"] = ((y - want).norm() / want.norm()).item()
        return out
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()
    llm = LLM(model=args.model, tokenizer=os.environ["TOKENIZER_DIR"], max_model_len=1024,
              gpu_memory_utilization=0.6, enforce_eager=args.enforce_eager)
    for name, err in llm.apply_model(compare(args.ref))[0].items():
        print(f"{name:24s} rel_err vs official {err:.2e}", flush=True)
    sp = SamplingParams(max_tokens=16, temperature=0)
    for n in (1, 16):
        outs = llm.generate(["The capital of France is"] * n, sp)
        print(f"batch {n}:", repr(outs[0].outputs[0].text), flush=True)


if __name__ == "__main__":
    main()
