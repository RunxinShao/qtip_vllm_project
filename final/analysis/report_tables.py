"""Recomputes every table of the write-up from the raw measurements and prints, for each one, the
files it was read from. Use it to go from a number in the report to the file that produced it.

Usage:  python final/analysis/perf_model.py          # first: writes out/perf_model.json
        python final/analysis/downstream_stats.py    # first: writes out/downstream.json
        python final/analysis/report_tables.py       # prints the tables, writes out/report_tables.md

CPU only (standard library). Table numbers follow final/report/report.html.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

ROOT = data.ROOT
OUT = Path(__file__).resolve().parent / "out"
LINES = []


def emit(s=""):
    LINES.append(s)
    print(s)


def table(title, sources, header, rows, note=None):
    emit(f"## {title}")
    emit()
    emit("Sources: " + "; ".join(f"`{s}`" for s in sources))
    emit()
    emit("| " + " | ".join(header) + " |")
    emit("|" + "---|" * len(header))
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")
    if note:
        emit()
        emit(note)
    emit()


def f(x, nd=2):
    return f"{x:.{nd}f}"


def t2_ppl():
    p = data.ppl()
    paper = {"bf16": "6.50", "qtip4": "6.61", "qtip3": "6.80", "qtip2": "7.82", "awq4": "-"}
    rows = []
    for c in ["bf16", "awq4", "qtip4", "qtip3", "qtip2"]:
        w, c4 = p[(c, "wikitext2")], p[(c, "c4")]
        rows.append([data.LABEL[c], data.BITS[c], f(w["vllm"], 4), f(w["official"], 4) if "official" in w else "-",
                     f(c4["vllm"], 4), f(c4["official"], 4) if "official" in c4 else "-", paper[c]])
    gaps = [abs(p[(c, d)]["vllm"] - p[(c, d)]["official"]) for c in ("qtip2", "qtip3", "qtip4")
            for d in ("wikitext2", "c4")]
    table("Table 3. Perplexity at context 8,192",
          ["stage1/results/summary_ppl.csv (from stage1/results/ppl/*.json)",
           "stage2/results/ppl/vllm_qtip{2,3,4}_ctx8192.json",
           "scripts: stage1/ppl_vllm.py, official QTIP eval_ppl.py via stage1/sbatch/ppl_qtip_official.sbatch"],
          ["config", "bits", "Wikitext2 vLLM", "official", "C4 vLLM", "official", "paper (W2)"], rows,
          f"Largest vLLM-vs-official gap over the six QTIP checks: {max(gaps):.4f}. "
          "Paper column: QTIP paper (arXiv:2406.11235), Table 8, typed in by hand.")


def t3_downstream():
    acc = data.downstream("rtx4090")
    rows = []
    for c in ["bf16", "awq4", "qtip4", "qtip3", "qtip2"]:
        a, g = acc[(c, "arc_challenge")], acc[(c, "gsm8k")]
        cell = lambda m, k: f"{100 * m[k]:.1f} ± {100 * m[k + '_stderr']:.1f}"  # noqa: E731
        rows.append([data.LABEL[c], data.BITS[c], cell(a, "acc"), cell(a, "acc_norm"),
                     cell(g, "exact_match_flexible"), cell(g, "exact_match_strict")])
    table("Table 4. Downstream accuracy (%), RTX 4090",
          ["final/eval/results/rtx4090/{config}.json (per-question rows: {config}_{task}_samples.jsonl)",
           "script: final/eval/downstream.py; paired CIs and McNemar tests: final/analysis/downstream_stats.py "
           "-> final/analysis/out/downstream.json"],
          ["config", "bits", "ARC-C acc", "ARC-C acc_norm", "GSM8K flexible", "GSM8K strict"], rows)
    stats = OUT / "downstream.json"
    if stats.exists():
        d = json.loads(stats.read_text())
        emit("Paired differences quoted in Section 7.2 (from `final/analysis/out/downstream.json`):")
        emit()
        items = d if isinstance(d, list) else d.get("pairs", d.get("comparisons", []))
        for r in items if isinstance(items, list) else []:
            if all(k in r for k in ("a", "b", "metric", "diff_pp", "ci95_pp", "mcnemar_p")):
                lo, hi = r["ci95_pp"]
                emit(f"- {r['a']} - {r['b']}, {r['task']} {r['metric']}: {r['diff_pp']:+.1f} pp "
                     f"[{lo:+.1f}, {hi:+.1f}], McNemar p = {r["mcnemar_p"]:.3f}")
        emit()


def sweep_table(gpu, title, cs, extra_sources=()):
    sw = data.sweep(gpu)
    rows = []
    for c in data.CONFIGS:
        cells = []
        for x in cs:
            if (c, x) in sw:
                cells.append(f"{sw[(c, x)]['tpot']:.2f} ({sw[('bf16', x)]['tpot'] / sw[(c, x)]['tpot']:.2f}x)")
            else:
                cells.append("-")
        r1, rmax = sw.get((c, 1), {}), sw.get((c, max(cs)), {})
        rows.append([data.LABEL[c], *cells, f"{r1.get('ttft', 0):.0f}", f"{rmax.get('tok_s', 0):,.0f}",
                     r1.get("reps", "-")])
    stds = [v["tpot_std"] for v in sw.values()]
    table(title, [f"stage2/results/{gpu}/sweep/{{config}}/c{{concurrency}}_rep{{n}}.json "
                  "(vllm bench serve output; TPOT = mean over repetitions of median_tpot_ms)",
                  f"server logs: stage2/results/{gpu}/logs/", *extra_sources,
                  "script: stage2/sbatch/sweep_all.sbatch -> stage1/sweep_serving.sh"],
          ["config", *[f"TPOT c={x} (ms, vs BF16)" for x in cs], "TTFT c=1 (ms)",
           f"tok/s c={max(cs)}", "reps"], rows,
          f"Largest standard deviation of TPOT across repetitions: {max(stds):.2f} ms.")


def kv_table():
    rows = []
    for gpu, util in (("a100", 0.3), ("l40s", 0.9), ("rtx4090", 0.9), ("h200", 0.17), ("h200", 0.9)):
        kv = data.kv_tokens(gpu)
        base = kv.get(("bf16", util))
        rows.append([gpu, util] + [f"{kv[(c, util)]:,} ({kv[(c, util)] / base:.2f}x)" if (c, util) in kv else "-"
                                   for c in data.CONFIGS])
    table("Figure 6, Section 7.6 and the KV-token columns of Tables 7 and 8: KV-cache capacity (tokens)",
          ["stage2/results/{gpu}/sweep/{config}/kv_cache_util{u}.txt (parsed from vLLM's startup log, "
           "stage2/results/{gpu}/logs/server_{config}_kvprobe.log)"],
          ["GPU", "gpu_memory_utilization", *[data.LABEL[c] for c in data.CONFIGS]], rows,
          "0.30 of an 80 GB A100 and 0.17 of a 141 GB H200 are both a 24 GB budget.")


def model_tables():
    m = json.loads((OUT / "perf_model.json").read_text())
    ce = m["composition_error"]
    emit("## Section 8.1. Composition check")
    emit()
    emit("Sources: `final/analysis/out/perf_model.json` (`composition`, `composition_error`), written by "
         "`final/analysis/perf_model.py` from `stage2/results/kernels_{a100,l40s}.json` and the sweeps.")
    emit()
    emit(f"- max |error|, 2- and 3-bit, A100 + L40S: {ce['max_abs_pct_2_3bit']:.1f}%")
    emit(f"- max |error|, all 18 points: {ce['max_abs_pct_all']:.1f}%")
    oos = m.get("out_of_sample_rtx4090") or {}
    if oos.get("composition_error"):
        e = oos["composition_error"]
        emit(f"- RTX 4090 (12 points): max |error| {e['max_abs_pct_all']:.1f}%, "
             f"2- and 3-bit {e['max_abs_pct_2_3bit']:.1f}%")
    emit()
    rows = []
    for gpu, c in m["calibration"].items():
        rows.append([gpu, c["device"], f(c["eta"], 3), f(c["kappa"], 2), f(c["fixed_ms"], 2), f(c["eta_awq"], 3)])
    table("Table 9. Model constants", ["final/analysis/out/perf_model.json (`calibration`)"],
          ["GPU", "kernel device", "eta (BF16)", "kappa", "t_fixed (ms)", "eta_AWQ"], rows)
    rows = []
    for name, p in m["predictions"].items():
        if name == "A100 PCIe 80GB":
            continue
        lo, hi = p["qtip2_speedup_vs_bf16"]
        alo, ahi = p["qtip2_speedup_vs_awq4"]
        rows.append([name, p["bw"], f"{p['compute_per_bandwidth']:.0f}", f"{lo:.2f}-{hi:.2f}x",
                     f"{alo:.2f}-{ahi:.2f}x", f"{p['bf16_tpot_ms'][0]:.1f}-{p['bf16_tpot_ms'][1]:.1f}",
                     f"{p['qtip2_tpot_ms'][0]:.1f}-{p['qtip2_tpot_ms'][1]:.1f}"])
    table("Table 10. Batch-1 predictions (frozen before the RTX 4090 and H200 were measured)",
          ["final/analysis/out/perf_model.json (`predictions`, `boundaries`)"],
          ["GPU", "TB/s", "SMs*GHz / TB/s", "QTIP2 vs BF16", "QTIP2 vs AWQ", "BF16 TPOT (ms)", "QTIP2 TPOT (ms)"],
          rows, "Boundaries (SMs*GHz per TB/s where QTIP 2-bit ties): BF16 "
          f"{m['boundaries']['bf16'][0]:.0f}-{m['boundaries']['bf16'][1]:.0f}, AWQ "
          f"{m['boundaries']['awq4'][0]:.0f}-{m['boundaries']['awq4'][1]:.0f}.")
    rows = []
    for key, label in (("out_of_sample_rtx4090", "RTX 4090"), ("out_of_sample_h200", "H200")):
        o = m.get(key) or {}
        for q, name in (("qtip2_speedup_vs_bf16", "QTIP2 / BF16 speed-up"), ("qtip2_speedup_vs_awq4", "QTIP2 / AWQ speed-up")):
            if q in o:
                b = o[q]
                rows.append([label, name, f"{b['predicted'][0]:.2f}-{b['predicted'][1]:.2f}x", f"{b['measured']:.2f}x",
                             "yes" if b["inside"] else "no"])
        for cfg in ("bf16", "awq4", "qtip2"):
            b = (o.get("tpot_ms") or {}).get(cfg)
            if b:
                rows.append([label, f"{data.LABEL[cfg]} TPOT (ms)", f"{b['predicted'][0]:.2f}-{b['predicted'][1]:.2f}",
                             f"{b['measured']:.2f}", "yes" if b["inside"] else "no"])
    table("Table 11. Out-of-sample tests of the frozen model",
          ["final/analysis/out/perf_model.json (`out_of_sample_rtx4090`, `out_of_sample_h200`)"],
          ["GPU", "quantity", "predicted", "measured", "inside band"], rows)
    rows = []
    for r in m["headroom_a100"]:
        if r["config"] == "qtip2":
            rows.append([r["concurrency"], f(r["measured_tpot"], 1), f(r["ideal_tpot"], 1),
                         f"{r['potential_gain']:.2f}x", f"{r['ideal_speedup_vs_bf16']:.2f}x"])
    table("Table 12. Shared-decode bound, A100, QTIP 2-bit", ["final/analysis/out/perf_model.json (`headroom_a100`)"],
          ["concurrency", "measured TPOT (ms)", "bound (ms)", "possible gain", "bound vs BF16"], rows)


def b1_kernels():
    kern, dev = data.kernels("a100")
    rows = [["BF16 (us)"] + [f"{kern[(2, m)]['bf16']:.0f}" for m in (1, 2, 4, 8, 64, 256)]]
    for bits in (2, 3, 4):
        rows.append([f"QTIP {bits}-bit"] + [f"{kern[(bits, m)]['qtip']:.0f}" for m in (1, 2, 4, 8, 64, 256)])
    one = []
    for gpu in ("l40s", "rtx4090"):
        k, _ = data.kernels(gpu)
        one.append(f"{gpu}: BF16 {k[(2, 1)]['bf16']:.0f}, QTIP 2/3/4-bit "
                   + "/".join(f"{k[(b, 1)]['qtip']:.0f}" for b in (2, 3, 4)) + " us")
    table(f"Table B1. Per-layer kernel times, {dev}",
          ["stage2/results/kernels_a100.json (and kernels_l40s.json, kernels_rtx4090.json)",
           "script: stage2/bench_kernels.py via stage2/sbatch/bench_kernels.sbatch; column `compiled` summed over "
           "the four linear layers"],
          ["tokens per step", "1", "2", "4", "8", "64", "256"], rows, "At one token: " + "; ".join(one) + ".")


def main():
    OUT.mkdir(exist_ok=True)
    emit("# Every table of the write-up, recomputed from the raw files")
    emit()
    emit("Generated by `python final/analysis/report_tables.py`. Each table names the files it was read from. "
         "Numbers not in a table here: Table 1 (positioning, text only), Table 2 (verification; scripts listed in "
         "Appendix A of the report, outputs recorded in docs/verification_records.md, sections 1-2), Section 7.5 single-matrix kernel times "
         "(stage2/bench_official_kernel.py and stage2/bench_kernels.py; recorded in docs/verification_records.md, section 3) and the "
         "tensor-core kernel trial (stage2/results/medium_batch_dot_a100.txt).")
    emit()
    t2_ppl()
    t3_downstream()
    sweep_table("a100", "Table 5. A100-SXM4-80GB serving", [1, 4, 16, 64, 128])
    sweep_table("h200", "Table 6. H200 141GB serving", [1, 4, 16, 64, 128])
    sweep_table("l40s", "Table 7. L40S-48GB serving, batch 1", [1])
    sweep_table("rtx4090", "Table 8. RTX 4090 24GB serving", [1, 4, 16, 64],
                ["environment record: final/cloud/runs/rtx4090/"])
    kv_table()
    model_tables()
    b1_kernels()
    (OUT / "report_tables.md").write_text("\n".join(LINES) + "\n")
    print(f"wrote {OUT / 'report_tables.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
