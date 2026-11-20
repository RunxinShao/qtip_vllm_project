"""汇总第 1 阶段所有结果 -> 表格（markdown/CSV）+ 图。只依赖 pandas、matplotlib，本地或集群都能跑。

    python stage1/analyze.py
输出：stage1/results/summary_*.csv / .md，stage1/figures/*.png
"""
import glob
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 论文 Table 8（Llama-3.1-8B-Instruct，Wikitext2，ctx 8192）
PAPER_W2 = {"bf16": 6.50, "qtip4": 6.61, "qtip3": 6.80, "qtip2": 7.82}
LABEL = {"bf16": "BF16", "awq4": "AWQ W4 g128 (community)", "gptq4": "GPTQ W4 g128 (community)",
         "qtip4": "QTIP 4-bit", "qtip3": "QTIP 3-bit", "qtip2": "QTIP 2-bit"}
COLOR = {"bf16": "#3b3b3b", "awq4": "#d9822b", "gptq4": "#2b8cbe", "qtip4": "#2ca25f",
         "qtip3": "#41ae76", "qtip2": "#99d8c9"}
# 线性层名义 bits/weight（g128 的 scale/zero 额外约 0.1-0.25 bit，下面另用文件大小算实际值）
NOMINAL_BPW = {"bf16": 16, "awq4": 4, "gptq4": 4, "qtip4": 4, "qtip3": 3, "qtip2": 2}
# 由模型文件大小反推：(文件字节 − embedding − lm_head − tokenizer) × 8 / 6.98e9（见 docs/03 §3.5）
ACTUAL_BPW = {"bf16": 16.00, "awq4": 4.16, "gptq4": 4.17, "qtip4": 4.01, "qtip3": 3.01, "qtip2": 2.01}
FILE_GB = {"bf16": 16.07, "awq4": 5.74, "gptq4": 5.75, "qtip4": 5.61, "qtip3": 4.73, "qtip2": 3.86}


# ---------------- perplexity ----------------
def load_ppl():
    rows = []
    for f in glob.glob(str(RES / "ppl" / "*.json")):
        d = json.load(open(f))
        for ds in ("wikitext2", "c4"):
            if ds in d:
                rows.append({"config": d["name"], "backend": d["backend"], "seqlen": d["seqlen"],
                             "dataset": ds, "ppl": d[ds]["ppl"]})
    return pd.DataFrame(rows)


def ppl_tables(df):
    if df.empty:
        print("no ppl results yet"); return
    piv = df.pivot_table(index="config", columns=["dataset", "backend"], values="ppl")
    order = [c for c in ["bf16", "awq4", "gptq4", "qtip4", "qtip3", "qtip2"] if c in piv.index]
    piv = piv.loc[order]
    piv.to_csv(RES / "summary_ppl.csv")

    lines = ["| 配置 | 实际 bpw | 文件 GB | Wikitext2 (官方脚本) | Wikitext2 (vLLM) | 论文值 | 差值 | C4 (官方脚本) | C4 (vLLM) |",
             "|---|---|---|---|---|---|---|---|---|"]
    def g(c, ds, be):
        try: return piv.loc[c, (ds, be)]
        except KeyError: return float("nan")
    for c in order:
        w_off, w_v = g(c, "wikitext2", "qtip_official_eval_ppl"), g(c, "wikitext2", "vllm")
        paper = PAPER_W2.get(c, float("nan"))
        diff = w_off - paper
        fmt = lambda x: "—" if pd.isna(x) else f"{x:.3f}"
        lines.append(f"| {LABEL[c]} | {ACTUAL_BPW[c]:.2f} | {FILE_GB[c]:.2f} | {fmt(w_off)} | {fmt(w_v)} | {fmt(paper)} | "
                     f"{'—' if pd.isna(diff) else f'{diff:+.3f}'} | {fmt(g(c,'c4','qtip_official_eval_ppl'))} | "
                     f"{fmt(g(c,'c4','vllm'))} |")
    (RES / "summary_ppl.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 图：质量 vs bits per weight（H1 的雏形）
    w2 = df[df.dataset == "wikitext2"].copy()
    w2["value"] = w2["ppl"]
    best = w2.sort_values("backend").groupby("config").first()   # 官方脚本优先，其次 vLLM
    fig, ax = plt.subplots(figsize=(6, 4))
    q = [c for c in ["qtip2", "qtip3", "qtip4"] if c in best.index]
    if q:
        ax.plot([ACTUAL_BPW[c] for c in q], [best.loc[c, "value"] for c in q], "o-",
                color=COLOR["qtip3"], label="QTIP (official checkpoints)")
    for c, m in (("awq4", "s"), ("gptq4", "^")):
        if c in best.index:
            ax.plot(ACTUAL_BPW[c], best.loc[c, "value"], m, color=COLOR[c], ms=9, label=LABEL[c])
    if "bf16" in best.index:
        ax.axhline(best.loc["bf16", "value"], color=COLOR["bf16"], ls="--", lw=1,
                   label=f"BF16 ({best.loc['bf16', 'value']:.2f})")
    ax.plot(list(map(NOMINAL_BPW.get, ["qtip2", "qtip3", "qtip4"])),
            [PAPER_W2[c] for c in ["qtip2", "qtip3", "qtip4"]], "x", color="gray", label="paper (Table 8)")
    ax.set_xlabel("bits per weight (linear layers)")
    ax.set_ylabel("Wikitext2 perplexity (ctx 8192) ↓")
    ax.set_xticks([2, 3, 4]); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Quality vs bits: Llama-3.1-8B-Instruct")
    fig.tight_layout(); fig.savefig(FIG / "ppl_vs_bits.png", dpi=200); plt.close(fig)


# ---------------- serving sweep ----------------
def load_sweep():
    rows = []
    for f in glob.glob(str(RES / "sweep" / "*" / "c*_rep*.json")):
        d = json.load(open(f))
        cfg = Path(f).parent.name
        m = re.match(r"c(\d+)_rep(\d+)\.json", Path(f).name)
        rows.append({
            "config": cfg, "concurrency": int(m.group(1)), "rep": int(m.group(2)),
            "tpot_median_ms": d.get("median_tpot_ms"), "tpot_p99_ms": d.get("p99_tpot_ms"),
            "ttft_median_ms": d.get("median_ttft_ms"), "ttft_p99_ms": d.get("p99_ttft_ms"),
            "output_tok_s": d.get("output_throughput"), "completed": d.get("completed"),
        })
    return pd.DataFrame(rows)


def kv_info():
    out = {}
    for f in glob.glob(str(RES / "sweep" / "*" / "kv_cache_util*.txt")):
        cfg = Path(f).parent.name
        util = re.search(r"util([0-9.]+)\.txt", f).group(1)
        txt = open(f).read()
        tok = re.search(r"GPU KV cache size: ([\d,]+) tokens", txt)
        blk = re.search(r"num_gpu_blocks=\"?(\d+)", txt)
        out[(cfg, util)] = {"kv_tokens": int(tok.group(1).replace(",", "")) if tok else None,
                            # /metrics 只在 0.30 探测时抓了；否则按 block_size=16 从 token 数换算
                            "num_gpu_blocks": int(blk.group(1)) if blk else
                            (int(tok.group(1).replace(",", "")) // 16 if tok else None)}
    return out


def sweep_tables(df):
    if df.empty:
        print("no sweep results yet"); return
    agg = df.groupby(["config", "concurrency"]).agg(
        tpot_ms=("tpot_median_ms", "mean"), tpot_std=("tpot_median_ms", "std"),
        tpot_p99_ms=("tpot_p99_ms", "mean"), ttft_ms=("ttft_median_ms", "mean"),
        ttft_p99_ms=("ttft_p99_ms", "mean"),
        out_tok_s=("output_tok_s", "mean"), out_std=("output_tok_s", "std"), reps=("rep", "count")
    ).reset_index()
    agg.to_csv(RES / "summary_sweep.csv", index=False)
    lines = ["| 配置 | 并发 | TPOT 中位数 (ms) | TPOT P99 (ms) | TTFT 中位数 (ms) | 输出吞吐 (tok/s) | 重复次数 |",
             "|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {LABEL.get(r.config, r.config)} | {r.concurrency} | {r.tpot_ms:.2f} ± {0 if pd.isna(r.tpot_std) else r.tpot_std:.2f} | "
                     f"{r.tpot_p99_ms:.2f} | {r.ttft_ms:.1f} | {r.out_tok_s:.0f} | {r.reps} |")
    kv = kv_info()
    if kv:
        lines += ["", "| 配置 | gpu_memory_utilization | KV cache tokens | KV blocks |", "|---|---|---|---|"]
        for (cfg, util), v in sorted(kv.items()):
            lines.append(f"| {LABEL.get(cfg, cfg)} | {util} | {v['kv_tokens']} | {v['num_gpu_blocks']} |")
    (RES / "summary_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cfg, g in agg.groupby("config"):
        g = g.sort_values("concurrency")
        kw = dict(color=COLOR.get(cfg), marker="o", label=LABEL.get(cfg, cfg), capsize=3)
        axes[0].errorbar(g.concurrency, g.tpot_ms, yerr=g.tpot_std.fillna(0), **kw)
        axes[1].errorbar(g.concurrency, g.out_tok_s, yerr=g.out_std.fillna(0), **kw)
    for ax, yl in zip(axes, ["TPOT median (ms/token) ↓", "output throughput (tok/s) ↑"]):
        ax.set_xscale("log", base=2); ax.set_xlabel("max concurrency"); ax.set_ylabel(yl)
        ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    axes[0].set_title("Decode latency vs concurrency (in=128, out=512)")
    axes[1].set_title("Throughput vs concurrency")
    fig.tight_layout(); fig.savefig(FIG / "tpot_throughput_vs_concurrency.png", dpi=200); plt.close(fig)

    # 相对 BF16 的加速比：直观看 "带宽优势随并发变化"（H2/H3 的雏形）
    if "bf16" in set(agg.config):
        base = agg[agg.config == "bf16"].set_index("concurrency").tpot_ms
        fig, ax = plt.subplots(figsize=(6, 4))
        for cfg, g in agg[agg.config != "bf16"].groupby("config"):
            g = g.set_index("concurrency").sort_index()
            ax.plot(g.index, base.reindex(g.index) / g.tpot_ms, "o-", color=COLOR.get(cfg), label=LABEL.get(cfg, cfg))
        ax.axhline(1, color="gray", lw=1, ls="--")
        ax.set_xscale("log", base=2); ax.set_xlabel("max concurrency")
        ax.set_ylabel("TPOT speedup over BF16 (×)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
        ax.set_title("4-bit TPOT speedup over BF16 vs concurrency")
        fig.tight_layout(); fig.savefig(FIG / "speedup_vs_concurrency.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ppl_tables(load_ppl())
    sweep_tables(load_sweep())
