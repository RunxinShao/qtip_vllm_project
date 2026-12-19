# Final deliverables: QTIP × vLLM

Everything for the final poster (Dec 16) and the write-up (Dec 18). All numbers come from measurements
already in this repository (`stage1/results`, `stage2/results`) or from the scripts below, which recompute
them. The GPU runs added for this folder are the downstream evaluation and the RTX 4090 speed runs, both on a
rented GPU (`cloud/`), and the H200 serving sweep on Explorer (`stage2/results/h200/`).

| Path | What it is |
|---|---|
| `poster/QTIP_vLLM_poster.pdf` | Poster, 48 × 36 in landscape (source: `poster/poster.html`) |
| `report/QTIP_vLLM_report.pdf` | Final report (write-up; source: `report/report.html`) |
| `figures/` | All figures as PNG and SVG. `fig_batch1_four_gpus` and `fig_gpu_map_tested` are the report's versions with the H200; the poster keeps `fig_batch1_gpus` and `fig_gpu_map` as printed |
| `analysis/data.py` | Loaders for the measured results in the repository |
| `analysis/perf_model.py` | Section 8 of the report: composition check, cross-GPU roofline model, and its out-of-sample tests on the RTX 4090 and the H200 |
| `analysis/report_tables.py` | Recomputes every table of the report from the raw files and names the files each one reads (`out/report_tables.md`) |
| `analysis/tcq_demo.py` | Section 2.3: bitshift trellis vs. scalar quantization on Gaussian data (numpy) |
| `analysis/incoherence_ablation.py` | Section 2.3: rotation × quantizer ablation on a synthetic heavy-tailed matrix (numpy) |
| `analysis/make_figures.py` | Draws every figure |
| `analysis/out/` | JSON outputs of the two analysis scripts |
| `eval/` | Q3 downstream evaluation (ARC-Challenge, GSM8K); results of the RTX 4090 run in `eval/results/rtx4090/` |
| `cloud/` | one-command runner for a rented GPU (evals, kernels, sweep) while the cluster is down; see `cloud/README.md` |
| `tools/render.py` | HTML → PDF for poster and report (headless Edge or Chrome) |
| `tools/pdf2png.ps1` | Windows only: rasterize PDF pages to PNG for a visual check |

## Rebuild everything (CPU only, about 3 minutes)

```bash
pip install numpy matplotlib pypdf            # pypdf is optional (page counts)
python final/analysis/perf_model.py
python final/analysis/downstream_stats.py
python final/analysis/report_tables.py       # every table of the report, with its source files
python final/analysis/tcq_demo.py
python final/analysis/incoherence_ablation.py
python final/analysis/make_figures.py
python final/tools/render.py all              # poster and report; needs Edge or Chrome
```

## Experiments run after the model was fixed

Both out-of-sample tests of `analysis/perf_model.py` are done; the model was not changed after either:

- **RTX 4090** (rented, 2026-12-15, `cloud/runs/rtx4090/`): QTIP 2-bit at batch 1 measured 2.52× BF16 (predicted 2.32–2.77×).
- **H200** (Explorer job 12509561, 2026-12-15, `stage2/results/h200/`): measured 0.68× BF16 (predicted 0.58–0.88×,
  committed in de69388 the day before). AWQ was 34% slower than its predicted band, so QTIP-vs-AWQ (0.53×) fell
  outside its band (0.27–0.48×). `perf_model.json["out_of_sample_h200"]` holds the comparison.

To repeat the H200 run: `sbatch --gres=gpu:h200:1 --export=ALL,TAG=h200 stage2/sbatch/sweep_all.sbatch`.

## Editing

- The poster size is set by `@page` and the `main` grid in `poster/poster.html`. Check that it still fits
  on one page after edits (`render.py` prints the page count).
- Figures read only `analysis/data.py` and `analysis/out/*.json`. Change data there, not in the figures.
- Colours: BF16 gray `#6b6b6b`, AWQ orange `#f47230`, QTIP blue ramp 4/3/2-bit `#84b9f3` / `#257de0` /
  `#0f4a96`. The set passes colour-vision-deficiency separation checks, and the figures carry direct labels.
