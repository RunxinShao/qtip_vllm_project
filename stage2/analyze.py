"""第 2 阶段结果汇总 -> stage2/results/summary_*.md + stage2/figures/*.png

    python stage2/analyze.py

读取：
  results/<gpu>/sweep/<config>/c<C>_rep<R>.json   vllm bench serve（stage1/sweep_serving.sh）
  results/<gpu>/sweep/<config>/kv_cache_util*.txt KV 容量
  results/kernels_<gpu>.json                      stage2/bench_kernels.py
  results/ppl/vllm_qtip*_ctx8192.json             stage2/sbatch/ppl_qtip_vllm.sbatch
"""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT.parent / "stage1"))
import analyze as s1  # noqa: E402  (stage1/analyze.py)

COLOR, LABEL = s1.COLOR, s1.LABEL

OFFICIAL_PPL = {"qtip2": (7.8195, 9.1991), "qtip3": (6.8039, 8.3145), "qtip4": (6.6091, 8.1280)}
ORDER = ["bf16", "awq4", "qtip4", "qtip3", "qtip2"]


def load_sweep(gpu):
    rows = []
    for f in glob.glob(str(RES / gpu / "sweep" / "*" / "c*_rep*.json")):
        d = json.load(open(f))
        m = re.match(r"c(\d+)_rep(\d+)\.json", Path(f).name)
        rows.append({"config": Path(f).parent.name, "concurrency": int(m.group(1)),
                     "rep": int(m.group(2)), "tpot": d.get("median_tpot_ms"),
                     "ttft": d.get("median_ttft_ms"), "tok_s": d.get("output_throughput")})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["config", "concurrency"]).agg(
        tpot=("tpot", "mean"), tpot_std=("tpot", "std"), ttft=("ttft", "mean"),
        tok_s=("tok_s", "mean"), reps=("rep", "count")).reset_index()


def sweep_report(gpu):
    agg = load_sweep(gpu)
    if agg.empty:
        return []
    base = agg[agg.config == "bf16"].set_index("concurrency").tpot
    lines = [f"### {gpu}", "", "| 配置 | 并发 | TPOT (ms) | 相对 BF16 加速 | TTFT (ms) | 输出吞吐 (tok/s) | 重复 |",
             "|---|---|---|---|---|---|---|"]
    for cfg in [c for c in ORDER if c in set(agg.config)]:
        for _, r in agg[agg.config == cfg].sort_values("concurrency").iterrows():
            sp = base.get(r.concurrency, float("nan")) / r.tpot
            std = 0 if pd.isna(r.tpot_std) else r.tpot_std
            lines.append(f"| {LABEL[cfg]} | {r.concurrency} | {r.tpot:.2f} ± {std:.2f} | {sp:.2f}× | "
                         f"{r.ttft:.0f} | {r.tok_s:.0f} | {r.reps} |")
    s1.RES = RES / gpu                  # stage1 kv_info() reads RES/sweep/*/kv_cache_util*.txt
    kv = s1.kv_info()
    if kv:
        lines += ["", "| 配置 | gpu_memory_utilization | KV cache tokens |", "|---|---|---|"]
        for (cfg, util), v in sorted(kv.items(), key=lambda t: (ORDER.index(t[0][0]), t[0][1])):
            lines.append(f"| {LABEL[cfg]} | {util} | {v['kv_tokens']} |")

    if agg.concurrency.nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for cfg in [c for c in ORDER if c in set(agg.config)]:
            g = agg[agg.config == cfg].sort_values("concurrency")
            axes[0].plot(g.concurrency, g.tpot, "o-", color=COLOR[cfg], label=LABEL[cfg])
            axes[1].plot(g.concurrency, base.reindex(g.concurrency).values / g.tpot, "o-",
                         color=COLOR[cfg], label=LABEL[cfg])
        axes[1].axhline(1, color="gray", lw=1, ls="--")
        for ax, yl in zip(axes, ["TPOT median (ms/token)", "TPOT speedup over BF16 (×)"]):
            ax.set_xscale("log", base=2)
            ax.set_xlabel("max concurrency")
            ax.set_ylabel(yl)
            ax.grid(alpha=.3, which="both")
            ax.legend(fontsize=8)
        axes[0].set_title(f"{gpu}: decode latency (in=128, out=512)")
        axes[1].set_title(f"{gpu}: speedup over BF16")
        fig.tight_layout()
        fig.savefig(FIG / f"tpot_{gpu}.png", dpi=200)
        plt.close(fig)
    return lines + [""]


def kernel_report(gpu):
    f = RES / f"kernels_{gpu}.json"
    if not f.exists():
        return []
    df = pd.DataFrame(json.load(open(f)))
    lines = [f"### {gpu}：每个解码层的线性层耗时（µs，torch.compile，四个层相加）", "",
             "| bits | tokens | BF16 | QTIP | QTIP/BF16 |", "|---|---|---|---|---|"]
    tot = df.groupby(["bits", "M"])[["bf16", "compiled"]].sum().reset_index()
    for _, r in tot.iterrows():
        lines.append(f"| {int(r.bits)} | {int(r.M)} | {r.bf16:.0f} | {r.compiled:.0f} | {r.compiled / r.bf16:.2f} |")
    fig, ax = plt.subplots(figsize=(6, 4))
    for bits, g in tot.groupby("bits"):
        ax.plot(g.M, g.bf16 / g.compiled, "o-", color=COLOR[f"qtip{bits}"], label=f"QTIP {bits}-bit")
    ax.axhline(1, color="gray", lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tokens per step")
    ax.set_ylabel("speedup over BF16 (×)")
    ax.set_title(f"{gpu}: Llama-3.1-8B decoder-layer linears")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"kernels_{gpu}.png", dpi=200)
    plt.close(fig)
    return lines + [""]


def ppl_report():
    lines = ["### Perplexity（ctx 8192）", "", "| 配置 | Wikitext2 vLLM | 官方 | 差 | C4 vLLM | 官方 | 差 |",
             "|---|---|---|---|---|---|---|"]
    for cfg, (w_ref, c_ref) in OFFICIAL_PPL.items():
        f = RES / "ppl" / f"vllm_{cfg}_ctx8192.json"
        if f.exists():
            d = json.load(open(f))
            w, c = d["wikitext2"]["ppl"], d["c4"]["ppl"]
            lines.append(f"| {LABEL[cfg]} | {w:.4f} | {w_ref:.4f} | {w - w_ref:+.4f} | "
                         f"{c:.4f} | {c_ref:.4f} | {c - c_ref:+.4f} |")
    return lines + [""]


if __name__ == "__main__":
    out = ppl_report()
    for gpu in ("a100", "h200", "l40s"):
        out += kernel_report(gpu) + sweep_report(gpu)
    (RES / "summary.md").write_text("\n".join(out))
    print("\n".join(out))
