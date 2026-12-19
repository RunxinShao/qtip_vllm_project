"""Figures for the final poster and write-up, from the measured results in the repository and the
performance model (final/analysis/out/perf_model.json, written by perf_model.py).

Usage:  python final/analysis/perf_model.py && python final/analysis/make_figures.py
Writes PNG (report) and SVG (poster) files to final/figures/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
MODEL = Path(__file__).resolve().parent / "out" / "perf_model.json"

# Colours follow the configuration in every figure. BF16 is the neutral baseline, AWQ the
# categorical orange, QTIP an ordinal blue ramp (darker = fewer bits). Checked with the dataviz
# palette validator: all-pairs CVD separation >= 14.5, normal-vision >= 17.5 (light surface).
COLOR = {"bf16": "#6b6b6b", "awq4": "#f47230", "qtip4": "#84b9f3", "qtip3": "#257de0",
         "qtip2": "#0f4a96"}
MARK = {"bf16": "o", "awq4": "s", "qtip4": "^", "qtip3": "D", "qtip2": "o"}
INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"
DPI = 220


def style(ax, xlabel=None, ylabel=None, grid="y"):
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b5b5")
    ax.tick_params(colors=INK2)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10.5, color=INK, pad=8)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=DPI)
    fig.savefig(FIG / name.replace(".png", ".svg"))   # vector copy for the poster
    plt.close(fig)
    print("wrote", name)


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def fig_quality(ppl, acc=None):
    """Wikitext2 perplexity, plus GSM8K and ARC-C accuracy when the Q3 results exist (else C4)."""
    panels = [("ppl", "wikitext2")] + ([("acc", "gsm8k"), ("acc", "arc_challenge")] if acc else [("ppl", "c4")])
    fig, axes = plt.subplots(1, len(panels), figsize=(10.6 if acc else 9.2, 3.3),
                             gridspec_kw={"width_ratios": [1.25, 1, 1] if acc else [1, 1]})
    q = ["qtip2", "qtip3", "qtip4"]
    for ax, (kind, ds) in zip(axes, panels):
        if kind == "ppl":
            name = {"wikitext2": "Wikitext2", "c4": "C4"}[ds]
            ax.plot([data.BITS[c] for c in q], [ppl[(c, ds)]["vllm"] for c in q], color="#9fb8d6",
                    linewidth=1.5, zorder=1)
            for c in data.CONFIGS:
                v = ppl[(c, ds)].get("vllm", ppl[(c, ds)].get("official"))
                ax.scatter(data.BITS[c], v, s=70, color=COLOR[c], marker=MARK[c], zorder=3,
                           edgecolor="white", linewidth=1.2)
                dx, dy, ha = {"qtip3": (-9, 0, "right"), "qtip4": (-8, -9, "right"),
                              "awq4": (8, 10, "left")}.get(c, (8, 0, "left"))
                ax.annotate(f"{data.LABEL[c]}  {v:.2f}", (data.BITS[c], v), xytext=(dx, dy),
                            textcoords="offset points", va="center", ha=ha, fontsize=8.5, color=INK)
            log2_axis(ax, [2, 3, 4, 8, 16])
            ax.set_xlim(0.55 if acc else 1.0, 40)
            style(ax, "bits per weight (log scale)", f"{name} perplexity (lower is better)")
            title(ax, f"{name} perplexity, context 8192")
            continue
        metric, name, ylim = {"gsm8k": ("exact_match_flexible", "GSM8K 5-shot, flexible", (44, 82)),
                              "arc_challenge": ("acc_norm", "ARC-Challenge 0-shot, acc_norm", (45, 60))}[ds]
        ax.plot([data.BITS[c] for c in q], [100 * acc[(c, ds)][metric] for c in q], color="#9fb8d6",
                linewidth=1.5, zorder=1)
        for c in data.CONFIGS:
            v, e = 100 * acc[(c, ds)][metric], 100 * acc[(c, ds)][metric + "_stderr"]
            ax.errorbar(data.BITS[c], v, yerr=e, fmt="none", ecolor=COLOR[c], elinewidth=1.2, capsize=2.5,
                        zorder=2)
            ax.scatter(data.BITS[c], v, s=60, color=COLOR[c], marker=MARK[c], zorder=3,
                       edgecolor="white", linewidth=1.2)
            dx, dy, ha = {"qtip2": (8, 0, "left"), "qtip3": (-8, 0, "right"), "qtip4": (-7, 8, "right"),
                          "awq4": (8, -8, "left"), "bf16": (8, 0, "left")}[c]
            ax.annotate(f"{v:.1f}", (data.BITS[c], v), xytext=(dx, dy), textcoords="offset points",
                        va="center", ha=ha, fontsize=8.5, color=INK)
        log2_axis(ax, [2, 3, 4, 8, 16])
        ax.set_xlim(1.6, 40)
        ax.set_ylim(*ylim)
        style(ax, "bits per weight (log scale)", "accuracy, % (higher is better)")
        title(ax, name)
        if ds == "gsm8k":
            handles = [Line2D([], [], color=COLOR[c], marker=MARK[c], linestyle="none", markersize=6,
                              markeredgecolor="white", label=data.LABEL[c]) for c in data.CONFIGS]
            ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right", handletextpad=0.2)
    note = ("QTIP points are measured in vLLM with our implementation; perplexity matches the official QTIP code "
            "to within 0.003.")
    if acc:
        note = ("QTIP: our vLLM implementation (perplexity within 0.003 of the official code). Accuracy: "
                "\u00b1 one standard error; n = 1,319 (GSM8K), 1,172 (ARC-C); RTX 4090.")
    fig.text(0.01, 0.005, note, fontsize=8, color=INK2)
    save(fig, "fig_quality.png")


def fig_a100_sweep(sweep):
    cs = [1, 4, 16, 64, 128]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.45))
    for c in data.CONFIGS:
        y = [sweep[(c, x)]["tpot"] for x in cs]
        sp = [sweep[("bf16", x)]["tpot"] / sweep[(c, x)]["tpot"] for x in cs]
        for ax, ys in ((axes[0], y), (axes[1], sp)):
            ax.plot(cs, ys, color=COLOR[c], marker=MARK[c], markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1)
    # The three QTIP lines meet at high concurrency, so they share one end label and the legend
    # tells the bit widths apart; BF16 and AWQ get their own end labels.
    q = ["qtip4", "qtip3", "qtip2"]
    t128 = {c: sweep[(c, 128)]["tpot"] for c in data.CONFIGS}
    s128 = {c: sweep[("bf16", 128)]["tpot"] / t128[c] for c in data.CONFIGS}
    lab = dict(fontsize=8, color=INK, va="center", textcoords="offset points")
    axes[0].annotate(f"BF16  {t128['bf16']:.1f} ms", (128, t128["bf16"]), xytext=(8, 5), **lab)
    axes[0].annotate(f"AWQ 4-bit  {t128['awq4']:.1f} ms", (128, t128["awq4"]), xytext=(8, -6), **lab)
    axes[0].annotate(f"QTIP 2/3/4-bit\n{min(t128[c] for c in q):.1f}-{max(t128[c] for c in q):.1f} ms",
                     (128, t128["qtip2"]), xytext=(8, 0), **lab)
    axes[1].annotate(f"AWQ 4-bit  {s128['awq4']:.2f}x", (128, s128["awq4"]), xytext=(8, 6), **lab)
    axes[1].annotate("BF16  1.00x", (128, 1), xytext=(8, -7), **lab)
    axes[1].annotate(f"QTIP 2/3/4-bit\n{min(s128[c] for c in q):.2f}-{max(s128[c] for c in q):.2f}x",
                     (128, s128["qtip2"]), xytext=(8, 0), **lab)
    handles = [Line2D([], [], color=COLOR[c], marker=MARK[c], markersize=6, linewidth=2,
                      markeredgecolor="white", label=data.LABEL[c]) for c in data.CONFIGS]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc="upper left", ncol=1)
    axes[1].axhline(1, color="#9c9c9c", linestyle="--", linewidth=1)
    for ax in axes:
        log2_axis(ax, cs)
        ax.set_xlim(0.8, 520)
    style(axes[0], "concurrent requests", "time per output token (ms)")
    style(axes[1], "concurrent requests", "speed-up over BF16 (x)")
    axes[0].set_ylim(0, 52)
    axes[1].set_ylim(0, 2.4)
    title(axes[0], "A100-SXM4: TPOT (lower is better)")
    title(axes[1], "A100-SXM4: speed-up over BF16")
    fig.text(0.01, 0.005, "vllm bench serve, random prompts, 128 input / 512 output tokens; mean of "
             "3 server restarts per point (std < 0.2 ms); all configurations in one job on one GPU.",
             fontsize=8, color=INK2)
    save(fig, "fig_a100_sweep.png")


def fig_batch1(sw_a, sw_l, sw_r=None):
    cfgs = ["awq4", "qtip4", "qtip3", "qtip2"]
    panels = [(sw_a, "A100-SXM4 (2.0 TB/s)"), (sw_l, "L40S (0.86 TB/s)")]
    if sw_r and all((c, 1) in sw_r for c in ["bf16"] + cfgs):
        panels.append((sw_r, "RTX 4090 (1.0 TB/s)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(9.2, 2.45), sharey=True)
    for ax, (sw, name) in zip(axes, panels):
        base = sw[("bf16", 1)]["tpot"]
        vals = [base / sw[(c, 1)]["tpot"] for c in cfgs]
        ys = list(range(len(cfgs)))[::-1]
        ax.barh(ys, vals, color=[COLOR[c] for c in cfgs], height=0.62, edgecolor="white",
                linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + 0.05, y, f"{v:.2f}x", va="center", fontsize=9, color=INK)
        ax.axvline(1, color="#9c9c9c", linestyle="--", linewidth=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([data.LABEL[c] for c in cfgs])
        ax.set_xlim(0, 3.5 if len(panels) == 2 else 3.7)
        style(ax, "batch-1 speed-up over BF16 (x)" if len(panels) == 2 else "speed-up over BF16 (x)",
              None, grid="x")
        title(ax, name)
    save(fig, "fig_batch1_gpus.png")


def fig_batch1_four(sweeps):
    """Report version of fig_batch1 with the H200: one small panel per GPU, ordered by compute per
    byte of bandwidth (SMs x GHz / TB/s), so the trend reads left-to-right, top-to-bottom.
    fig_batch1 (three GPUs) is kept unchanged for the printed poster."""
    cfgs = ["awq4", "qtip4", "qtip3", "qtip2"]
    panels = [(sweeps[k], name) for k, name in (
        ("l40s", "L40S: 0.86 TB/s, 414 SM·GHz per TB/s"),
        ("rtx4090", "RTX 4090: 1.0 TB/s, 320"),
        ("a100", "A100-SXM4: 2.0 TB/s, 75"),
        ("h200", "H200: 4.8 TB/s, 54")) if sweeps.get(k) and all((c, 1) in sweeps[k] for c in ["bf16"] + cfgs)]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.3), sharex=True, sharey=True)
    for ax, (sw, name) in zip(axes.flat, panels):
        base = sw[("bf16", 1)]["tpot"]
        vals = [base / sw[(c, 1)]["tpot"] for c in cfgs]
        ys = list(range(len(cfgs)))[::-1]
        ax.barh(ys, vals, color=[COLOR[c] for c in cfgs], height=0.62, edgecolor="white", linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + 0.05, y, f"{v:.2f}x", va="center", fontsize=8.5, color=INK, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        ax.axvline(1, color="#9c9c9c", linestyle="--", linewidth=1, zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([data.LABEL[c] for c in cfgs])
        ax.set_xlim(0, 3.6)
        style(ax, None, None, grid="x")
        title(ax, name)
    for ax in axes[1]:
        ax.set_xlabel("batch-1 speed-up over BF16 (x)", color=INK2)
    fig.text(0.01, 0.005, "Dashed line: BF16. Titles: memory bandwidth, then SMs x boost clock (GHz) per TB/s; "
             "panels ordered from high to low.", fontsize=7.5, color=INK2)
    save(fig, "fig_batch1_four_gpus.png")


def fig_kernels(kern_a, device):
    ms = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    fig, ax = plt.subplots(figsize=(6.4, 3.25))
    ax.axvspan(0.8, 5.6, color="#eef4fb", zorder=0)
    ax.text(1.0, 2050, "fused decode + GEMV\n(decode per token)", fontsize=8, color=INK2, va="top")
    ax.text(7.5, 2050, "decode whole matrix once per step, then cuBLAS", fontsize=8, color=INK2,
            va="top")
    ax.plot(ms, [kern_a[(2, m)]["bf16"] for m in ms], color=COLOR["bf16"], marker="o",
            linewidth=2, markersize=5, markeredgecolor="white")
    for bits in (4, 3, 2):
        ax.plot(ms, [kern_a[(bits, m)]["qtip"] for m in ms], color=COLOR[f"qtip{bits}"],
                marker=MARK[f"qtip{bits}"], linewidth=2, markersize=5, markeredgecolor="white")
    ax.annotate("BF16", (256, kern_a[(2, 256)]["bf16"]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)
    for bits, dy in ((4, 6), (3, -2), (2, -10)):
        ax.annotate(f"QTIP {bits}-bit", (256, kern_a[(bits, 256)]["qtip"]), xytext=(6, dy),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    log2_axis(ax, ms)
    ax.set_xlim(0.8, 600)
    ax.set_ylim(0, 2100)
    style(ax, "tokens per decode step", "linear layers of one decoder layer (us)")
    title(ax, f"{device}: where QTIP's time goes")
    save(fig, "fig_kernel_regimes.png")


def fig_kv(kv):
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    base = kv[("bf16", 0.3)]
    ys = list(range(len(data.CONFIGS)))[::-1]
    vals = [kv[(c, 0.3)] for c in data.CONFIGS]
    ax.barh(ys, [v / 1000 for v in vals], color=[COLOR[c] for c in data.CONFIGS], height=0.62,
            edgecolor="white", linewidth=2)
    for y, v in zip(ys, vals):
        ax.text(v / 1000 + 2, y, f"{v / 1000:.0f}k tokens ({v / base:.2f}x)", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([data.LABEL[c] for c in data.CONFIGS])
    ax.set_xlim(0, 200)
    style(ax, "KV cache capacity (thousand tokens)", None, grid="x")
    title(ax, "KV cache in a 24 GB budget (A100, 0.30 utilisation)")
    save(fig, "fig_kv_capacity.png")


def fig_pareto(sw_a, sw_l, ppl):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, sw, name in ((axes[0], sw_a, "A100-SXM4"), (axes[1], sw_l, "L40S")):
        for c in data.CONFIGS:
            x = sw[(c, 1)]["tpot"]
            y = ppl[(c, "wikitext2")].get("vllm")
            ax.scatter(x, y, s=80, color=COLOR[c], marker=MARK[c], edgecolor="white",
                       linewidth=1.2, zorder=3)
            off = {"bf16": (-8, 8, "right"), "awq4": (8, 8, "left"), "qtip4": (8, -9, "left"),
                   "qtip3": (8, 2, "left"), "qtip2": (8, 0, "left")}[c]
            if name == "A100-SXM4" and c == "qtip2":
                off = (8, -2, "left")
            if name == "L40S" and c == "awq4":
                off = (-9, 0, "right")
            ax.annotate(data.LABEL[c], (x, y), xytext=off[:2], textcoords="offset points",
                        ha=off[2], va="center", fontsize=8.5, color=INK)
        style(ax, "time per output token at batch 1 (ms, lower is better)",
              "Wikitext2 perplexity (lower is better)" if name == "A100-SXM4" else None, grid="both")
        title(ax, name)
    axes[0].set_xlim(0, 17)
    axes[1].set_xlim(0, 24)
    fig.text(0.01, 0.005, "Best is bottom-left. Same model (Llama-3.1-8B-Instruct), same vLLM, "
             "128 input / 512 output tokens.", fontsize=8, color=INK2)
    save(fig, "fig_quality_vs_speed.png")


def fig_parity(model):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    oos = (model.get("out_of_sample_rtx4090") or {}).get("composition", [])
    top = max([r[k] for r in model["composition"] + oos for k in ("measured_tpot", "predicted_tpot")])
    lim = (0, max(56, 8 * int(top * 1.06 / 8 + 1)))
    ax.fill_between(lim, [lim[0] * 0.9, lim[1] * 0.9], [lim[0] * 1.1, lim[1] * 1.1],
                    color="#f1f1f1", zorder=0)
    ax.plot(lim, lim, color="#9c9c9c", linewidth=1, linestyle="--", zorder=1)
    ax.text(0.80 * lim[1], 0.66 * lim[1], "+/-10%", fontsize=8, color=INK2, rotation=40,
            ha="center", va="center")
    for r in model["composition"]:
        mk = "o" if r["gpu"] == "a100" else "*"
        ax.scatter(r["measured_tpot"], r["predicted_tpot"], s=60 if mk == "o" else 130,
                   color=COLOR[r["config"]], marker=mk, edgecolor="white", linewidth=1,
                   zorder=3 if mk == "o" else 5)
    for r in oos:
        ax.scatter(r["measured_tpot"], r["predicted_tpot"], s=46, color=COLOR[r["config"]],
                   marker="D", edgecolor="#191919", linewidth=0.8, zorder=4)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    style(ax, "measured TPOT (ms)", "predicted from kernel times (ms)", grid="both")
    title(ax, "Linear layers explain the gap")
    handles = [Line2D([], [], color=COLOR[c], marker="o", linestyle="", label=data.LABEL[c])
               for c in ("qtip4", "qtip3", "qtip2")]
    handles += [Line2D([], [], color="#7a7a7a", marker="o", linestyle="", label="A100, c = 1-128"),
                Line2D([], [], color="#7a7a7a", marker="*", markersize=11, linestyle="",
                       label="L40S, c = 1")]
    if oos:
        cs = sorted({r["concurrency"] for r in oos})
        handles.append(Line2D([], [], color="#7a7a7a", marker="D", markeredgecolor="#191919",
                              linestyle="", label=f"RTX 4090, c = {cs[0]}-{cs[-1]} (new GPU)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig_model_parity.png")


def fig_gpu_map(model, sw_a, sw_l, keys=("out_of_sample_rtx4090",), out="fig_gpu_map.png"):
    """keys: the out-of-sample tests to draw as filled diamonds. The poster version shows only the
    RTX 4090; the report version (fig_gpu_map_tested.png) adds the H200."""
    pred, bounds = model["predictions"], model["boundaries"]
    measured_speedup = {"a100": sw_a[("bf16", 1)]["tpot"] / sw_a[("qtip2", 1)]["tpot"],
                        "l40s": sw_l[("bf16", 1)]["tpot"] / sw_l[("qtip2", 1)]["tpot"]}
    tests = {}
    for k in keys:
        o = model.get(k) or {}
        if (o.get("qtip2_speedup_vs_bf16") or {}).get("measured") is not None:
            tests[o["spec"]] = o["qtip2_speedup_vs_bf16"]["measured"]
    oos_speedup = next(iter(tests.values()), None)
    fig, ax = plt.subplots(figsize=(6.6, 4.15))
    xs = [0.2, 7]
    band = {"bf16": "#dcdcdc", "awq4": "#fbd3bd"}
    for key in ("bf16", "awq4"):
        lo, hi = bounds[key]
        ax.fill_between(xs, [lo * x for x in xs], [hi * x for x in xs], color=band[key],
                        zorder=0, linewidth=0)
    for name, p in pred.items():
        if name == "A100 PCIe 80GB":
            continue
        measured = p.get("measured")
        new = name in tests
        x, y = p["bw"], p["sms"] * p["ghz"]
        ax.scatter(x, y, s=62 if new else 70, marker="D" if new else "o", zorder=3,
                   facecolor="#191919" if measured or new else "white", edgecolor="#191919",
                   linewidth=1.4)
        short = name.replace(" 80GB", "").replace(" SXM4", "").replace(" SXM5", "")
        if new:
            lo, hi = p["qtip2_speedup_vs_bf16"]
            label = f"{short}\n{tests[name]:.2f}x measured\n(predicted {lo:.1f}-{hi:.1f}x)"
        elif measured:
            label = f"{short}\n{measured_speedup[measured]:.2f}x measured"
        else:
            lo, hi = p["qtip2_speedup_vs_bf16"]
            label = f"{short}\n{lo:.1f}-{hi:.1f}x"
        dx, dy, ha, va = {"H100 SXM5": (-9, 0, "right", "center"),
                          "A100 SXM4 80GB": (9, -4, "left", "center"),
                          "RTX 3090": (9, -6, "left", "center"),
                          "RTX 4090": (9, 4, "left", "center"),
                          "L40S": (0, 9, "center", "bottom")}.get(name, (9, 0, "left", "center"))
        if new and name == "H200":       # three-line label: below the point, clear of the right edge
            dx, dy, ha, va = 0, -9, "center", "top"
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va=va, fontsize=8, color=INK, linespacing=0.95)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xs)
    ax.set_ylim(60, 700)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([100, 200, 400])
    ax.set_yticklabels(["100", "200", "400"])
    ax.minorticks_off()
    style(ax, "memory bandwidth (TB/s, log)", "SMs x boost clock (GHz, log)", grid="both")
    title(ax, "Where QTIP 2-bit pays off at batch 1")
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="#191919",
                      markeredgecolor="#191919", label="measured GPU (model built from these)"),
               *([Line2D([], [], marker="D", linestyle="", markerfacecolor="#191919",
                         markeredgecolor="#191919", label="measured later, out-of-sample test")]
                 if oos_speedup is not None else []),
               Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                      markeredgecolor="#191919", label="model prediction, QTIP 2-bit vs BF16"),
               plt.Rectangle((0, 0), 1, 1, color=band["awq4"], label="QTIP 2-bit ties AWQ 4-bit"),
               plt.Rectangle((0, 0), 1, 1, color=band["bf16"], label="QTIP 2-bit ties BF16")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    ax.text(6.6, 66, "above a band, QTIP 2-bit is faster than that baseline", fontsize=8,
            color=INK2, ha="right", va="bottom")
    save(fig, out)


def fig_tcq(tcq):
    fig, ax = plt.subplots(figsize=(5.4, 2.85))
    ls = [r["L"] for r in tcq["trellis"]]
    mse = [r["mse"] for r in tcq["trellis"]]
    ax.axhline(tcq["lloyd_max"], color=COLOR["awq4"], linewidth=1.5, linestyle="--")
    ax.axhline(tcq["rate_distortion_bound"], color=INK2, linewidth=1.2, linestyle=":")
    ax.plot(ls, mse, color=COLOR["qtip2"], marker="o", linewidth=2, markersize=6,
            markeredgecolor="white")
    ax.text(19.3, tcq["lloyd_max"] - 0.0012, f"best scalar quantizer (Lloyd-Max) {tcq['lloyd_max']:.4f}",
            va="top", ha="right", fontsize=8, color=INK)
    ax.text(19.3, tcq["rate_distortion_bound"] + 0.0012,
            f"rate-distortion limit D(R) = {tcq['rate_distortion_bound']:.4f}", va="bottom", ha="right",
            fontsize=8, color=INK)
    ax.annotate(f"bitshift trellis\nL = {ls[-1]}: {mse[-1]:.4f}", (ls[-1], mse[-1]), xytext=(8, 4),
                textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(ls)
    ax.set_xlim(1.5, 19.5)
    ax.set_ylim(0.055, 0.125)
    style(ax, "trellis window L (bits); QTIP uses L = 16", "MSE on Gaussian data, 2 bits/weight")
    title(ax, "A longer trellis window closes the gap to the limit")
    save(fig, "fig_tcq_demo.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    ppl = data.ppl()
    sw_a, sw_l = data.sweep("a100"), data.sweep("l40s")
    kern_a, dev_a = data.kernels("a100")
    model = json.loads(MODEL.read_text())
    acc = data.downstream("rtx4090")
    fig_quality(ppl, acc or None)
    fig_a100_sweep(sw_a)
    sw_r = data.sweep("rtx4090")
    fig_batch1(sw_a, sw_l, sw_r)
    fig_kernels(kern_a, dev_a.replace("NVIDIA ", "").replace("-80GB", "").replace(" 80GB", ""))
    fig_kv(data.kv_tokens("a100"))
    fig_pareto(sw_a, sw_l, ppl)
    fig_parity(model)
    fig_gpu_map(model, sw_a, sw_l)
    # Report-only figures with the H200 (measured after the poster was printed).
    sw_h = data.sweep("h200")
    fig_batch1_four({"a100": sw_a, "l40s": sw_l, "rtx4090": sw_r, "h200": sw_h})
    fig_gpu_map(model, sw_a, sw_l, keys=("out_of_sample_rtx4090", "out_of_sample_h200"),
                out="fig_gpu_map_tested.png")
    tcq = Path(MODEL.parent / "tcq_demo.json")
    if tcq.exists():
        fig_tcq(json.loads(tcq.read_text()))


if __name__ == "__main__":
    main()
