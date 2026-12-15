"""Paired comparisons of the Q3 downstream results (same questions for every configuration).

    python final/analysis/downstream_stats.py [results_dir]   # default: final/eval/results/rtx4090

For each pair (A, B) and metric it reports the accuracy difference A - B in percentage points with a
95% confidence interval from the per-question paired differences (normal approximation), plus the
exact two-sided McNemar (sign) test p-value on the discordant questions. Writes analysis/out/downstream.json.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "eval" / "results" / "rtx4090"
METRICS = {"arc_challenge": ["acc", "acc_norm"], "gsm8k": ["exact_match_strict", "exact_match_flexible"]}
PAIRS = [("qtip4", "bf16"), ("qtip3", "bf16"), ("qtip2", "bf16"), ("awq4", "bf16"),
         ("qtip4", "awq4"), ("qtip3", "awq4"), ("qtip2", "qtip3")]


def load(cfg, task):
    rows = [json.loads(l) for l in open(RES / f"{cfg}_{task}_samples.jsonl")]
    return {r.get("idx", r.get("id")): r for r in rows}   # GSM8K rows carry idx, ARC rows id


def mcnemar_p(b, c):
    """Exact two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    out = []
    for task, metrics in METRICS.items():
        for a, b in PAIRS:
            ra, rb = load(a, task), load(b, task)
            assert ra.keys() == rb.keys()
            for m in metrics:
                d = [ra[i][m] - rb[i][m] for i in ra]
                n = len(d)
                mean = sum(d) / n
                sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
                se = sd / math.sqrt(n)
                wins = sum(1 for x in d if x > 0)
                losses = sum(1 for x in d if x < 0)
                row = {"task": task, "metric": m, "a": a, "b": b, "n": n, "diff_pp": 100 * mean,
                       "ci95_pp": [100 * (mean - 1.96 * se), 100 * (mean + 1.96 * se)],
                       "a_better": wins, "b_better": losses, "mcnemar_p": mcnemar_p(wins, losses)}
                out.append(row)
                print(f"{task:13s} {m:21s} {a:5s}-{b:5s} {row['diff_pp']:+6.1f} pp "
                      f"[{row['ci95_pp'][0]:+5.1f}, {row['ci95_pp'][1]:+5.1f}]  p={row['mcnemar_p']:.3g}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "downstream.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
