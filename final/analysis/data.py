"""Loads the measured results already in the repository (stage1/ and stage2/results/).

Nothing here is new data: every function reads files produced by the existing sbatch scripts.
"""

import glob
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S1 = ROOT / "stage1" / "results"
S2 = ROOT / "stage2" / "results"

CONFIGS = ["bf16", "awq4", "qtip4", "qtip3", "qtip2"]
LABEL = {"bf16": "BF16", "awq4": "AWQ 4-bit", "qtip4": "QTIP 4-bit", "qtip3": "QTIP 3-bit",
         "qtip2": "QTIP 2-bit"}
BITS = {"bf16": 16.0, "awq4": 4.16, "qtip4": 4.0, "qtip3": 3.0, "qtip2": 2.0}

# Llama-3.1-8B: 32 decoder layers, four linear layers each (out x in), LM head kept in BF16.
N_LAYERS = 32
LINEAR = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096), "gate_up_proj": (28672, 4096),
          "down_proj": (4096, 14336)}
WEIGHTS_PER_LAYER = sum(m * k for m, k in LINEAR.values())          # 218,103,808
LM_HEAD_BYTES = 128256 * 4096 * 2


def sweep(gpu):
    """{(config, concurrency): {"tpot", "tpot_std", "ttft", "tok_s", "reps"}} from vllm bench serve."""
    raw = {}
    for f in glob.glob(str(S2 / gpu / "sweep" / "*" / "c*_rep*.json")):
        d = json.loads(Path(f).read_text())
        m = re.match(r"c(\d+)_rep(\d+)\.json", Path(f).name)
        raw.setdefault((Path(f).parent.name, int(m.group(1))), []).append(d)
    out = {}
    for key, runs in raw.items():
        tpot = [r["median_tpot_ms"] for r in runs]
        out[key] = {
            "tpot": statistics.mean(tpot),
            "tpot_std": statistics.stdev(tpot) if len(tpot) > 1 else 0.0,
            "ttft": statistics.mean(r["median_ttft_ms"] for r in runs),
            "tok_s": statistics.mean(r["output_throughput"] for r in runs),
            "reps": len(runs),
        }
    return out


def kv_tokens(gpu):
    """{(config, gpu_memory_utilization): KV cache tokens} from the kvprobe logs."""
    out = {}
    for f in glob.glob(str(S2 / gpu / "sweep" / "*" / "kv_cache_util*.txt")):
        util = float(re.search(r"util([\d.]+)\.txt", f).group(1))
        m = re.search(r"([\d,]+)\s*tokens", Path(f).read_text())
        if m:
            out[(Path(f).parent.name, util)] = int(m.group(1).replace(",", ""))
    return out


def kernels(gpu):
    """Per-layer kernel times (us) summed over the four linear layers of one decoder layer:
    {(bits, tokens): {"bf16", "qtip", "dequant", "fused"}}. "qtip" is the torch.compile'd
    QTIP apply (Hadamard + decode + matmul), the number used in Section 7.5 of the report."""
    rows = json.loads((S2 / f"kernels_{gpu}.json").read_text())
    out = {}
    for r in rows:
        a = out.setdefault((r["bits"], r["M"]), {"bf16": 0.0, "qtip": 0.0, "dequant": 0.0,
                                                 "fused": 0.0})
        a["bf16"] += r["bf16"]
        a["qtip"] += r["compiled"]
        a["dequant"] += r["dequant"]
        a["fused"] += r.get("gemm", 0.0) or 0.0
    return out, rows[0]["gpu"]


def ppl():
    """{(config, dataset): {"vllm": x, "official": y}} for Wikitext2 and C4 at ctx 8192."""
    out = {}
    lines = (S1 / "summary_ppl.csv").read_text().splitlines()
    datasets, backends = lines[0].split(",")[1:], lines[1].split(",")[1:]
    for line in lines[3:]:
        cells = line.split(",")
        for ds, be, v in zip(datasets, backends, cells[1:]):
            if v:
                key = "official" if be.startswith("qtip_official") else "vllm"
                out.setdefault((cells[0], ds), {})[key] = float(v)
    for f in glob.glob(str(S2 / "ppl" / "vllm_qtip*_ctx8192.json")):
        d = json.loads(Path(f).read_text())
        cfg = re.search(r"vllm_(qtip\d)_", f).group(1)
        for ds in ("wikitext2", "c4"):
            v = d.get(ds) if isinstance(d.get(ds), (int, float)) else (d.get(ds) or {}).get("ppl")
            if v is not None:
                out.setdefault((cfg, ds), {})["vllm"] = float(v)
    return out


def downstream(tag="rtx4090"):
    """Q3 task accuracy, {(config, task): metrics}, from final/eval/results/<tag>/<config>.json."""
    res = {}
    for f in sorted((ROOT / "final" / "eval" / "results" / tag).glob("*.json")):
        d = json.loads(f.read_text())
        for task, m in d["tasks"].items():
            res[(d["name"], task)] = m
    return res
