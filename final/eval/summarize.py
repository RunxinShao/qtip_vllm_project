"""Markdown table of the downstream results in final/eval/results/*.json (with standard errors).

    python final/eval/summarize.py [results_dir]     # default: final/eval/results
"""

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
ORDER = ["bf16", "awq4", "gptq4", "qtip4", "qtip3", "qtip2"]
LABEL = {"bf16": "BF16", "awq4": "AWQ 4-bit", "gptq4": "GPTQ 4-bit", "qtip4": "QTIP 4-bit",
         "qtip3": "QTIP 3-bit", "qtip2": "QTIP 2-bit"}
COLS = [("arc_challenge", "acc", "ARC-C acc"), ("arc_challenge", "acc_norm", "ARC-C acc_norm"),
        ("gsm8k", "exact_match_strict", "GSM8K strict"), ("gsm8k", "exact_match_flexible", "GSM8K flexible")]


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else RES
    results = {}
    for f in res.glob("*.json"):
        d = json.loads(f.read_text())
        results[d["name"]] = d["tasks"]
    if not results:
        print("No results yet in", res)
        return
    print("| Config | " + " | ".join(c[2] for c in COLS) + " |")
    print("|---" * (len(COLS) + 1) + "|")
    for name in sorted(results, key=lambda n: ORDER.index(n) if n in ORDER else 99):
        cells = []
        for task, metric, _ in COLS:
            t = results[name].get(task)
            cells.append(f"{100 * t[metric]:.1f} ± {100 * t[metric + '_stderr']:.1f}" if t else "-")
        print(f"| {LABEL.get(name, name)} | " + " | ".join(cells) + " |")
    n = {task: next((r[task]["n"] for r in results.values() if task in r), 0) for task in ("arc_challenge", "gsm8k")}
    print(f"\nPercent, ± one standard error. n = {n['arc_challenge']} (ARC-C), {n['gsm8k']} (GSM8K).")


if __name__ == "__main__":
    main()
