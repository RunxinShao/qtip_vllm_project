"""Per-layer latency of QTIP vs a dense BF16 GEMM for Llama-3.1-8B's fused layers.

    PYTHONPATH=$WORK/vllm-dev python stage2/bench_kernels.py --out stage2/results/kernels_a100.json

For each layer (qkv_proj, o_proj, gate_up_proj, down_proj), bit width and token
count M it reports microseconds (triton.testing.do_bench_cudagraph, median):
  bf16     F.linear with a dense BF16 weight (cuBLAS)
  qtip     QTIPLinearMethod.apply: Hadamards + decode-and-multiply + concat
  compiled the same under torch.compile (elementwise ops fused, as in vLLM)
  gemm     the fused decode+GEMM Triton kernel alone, summed over the shards
  dequant  decoding all shards to fp16 (the M > 8 path, before cuBLAS)
plus the fused kernel's effective weight bandwidth in GB/s.
Weights are random bitstreams: decode cost does not depend on the values.
"""
import argparse
import json

import torch
import torch.nn.functional as F
from triton.testing import do_bench_cudagraph

from vllm.model_executor.layers.quantization.qtip import QTIPConfig, QTIPLinearMethod
from vllm.model_executor.layers.quantization.utils import qtip_utils

LAYERS = {"qkv_proj": ([4096, 1024, 1024], 4096), "o_proj": ([4096], 4096),
          "gate_up_proj": ([14336, 14336], 4096), "down_proj": ([4096], 14336)}


def us(fn):
    return do_bench_cudagraph(fn, rep=200) * 1e3


def make_layer(bits, sizes, k):
    method = QTIPLinearMethod(QTIPConfig(bits))
    layer = torch.nn.Module()
    method.create_weights(layer, k, sizes, k, sum(sizes), torch.bfloat16)
    layer.trellis.data.random_(-(2**15), 2**15)
    layer.SU.data.copy_(torch.randn_like(layer.SU).sign())
    layer.SV.data.normal_()
    layer.tlut.data.normal_()
    layer.cuda()
    method.process_weights_after_loading(layer)
    return method, layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch._dynamo.config.cache_size_limit = 64
    gpu = torch.cuda.get_device_name()
    rows = []
    for bits in (2, 3, 4):
        for name, (sizes, k) in LAYERS.items():
            method, layer = make_layer(bits, sizes, k)
            compiled = torch.compile(lambda x: method.apply(layer, x), dynamic=False)
            w_bf16 = torch.randn(sum(sizes), k, dtype=torch.bfloat16, device="cuda")
            shards = list(zip(layer.trellis.split(layer.qtip_rows), layer.tlut, sizes))
            dequant = us(lambda: [qtip_utils.dequantize(w, c, m, k) for w, c, m in shards])
            for M in map(int, args.tokens.split(",")):
                x = torch.randn(M, k, dtype=torch.bfloat16, device="cuda")
                xh = x.half()
                r = {"gpu": gpu, "bits": bits, "layer": name, "out": sum(sizes), "in": k,
                     "M": M, "bf16": us(lambda: F.linear(x, w_bf16)),
                     "qtip": us(lambda: method.apply(layer, x)),
                     "compiled": us(lambda: compiled(x)), "dequant": dequant}
                if M <= qtip_utils.FUSED_MAX_TOKENS:
                    r["gemm"] = us(lambda: [qtip_utils.gemm(xh, w, c, m) for w, c, m in shards])
                    r["gemm_GBps"] = sum(sizes) * k * bits / 8 / (r["gemm"] * 1e-6) / 1e9
                rows.append(r)
                print(json.dumps(r), flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
