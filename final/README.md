# Final deliverables: QTIP × vLLM

Everything for the final poster (Dec 16) and the write-up (Dec 18). All numbers come from measurements
already in this repository (`stage1/results`, `stage2/results`) or from the scripts below, which recompute
them. The only new GPU runs for this folder are the downstream evaluation and the RTX 4090 speed runs, both on a
rented GPU (`cloud/`).

| Path | What it is |
|---|---|
| `poster/QTIP_vLLM_poster.pdf` | Poster, 48 × 36 in landscape (source: `poster/poster.html`) |
| `poster/pitch_script.md` | 60-second and 3-minute pitch (three speakers) plus Q&A preparation |
| `report/QTIP_vLLM_report.pdf` | Final report draft (source: `report/report.html`) |
| `slides/QTIP_vLLM_slides.pdf` | 12-slide 16:9 deck, in case the final is a talk (source: `slides/slides.html`) |
| `slides/talk_script.md` | About 9-minute talk script for the deck, three speakers |
| `figures/` | All figures as PNG (report) and SVG (poster) |
| `analysis/data.py` | Loaders for the measured results in the repository |
| `analysis/perf_model.py` | Section 8 of the report: composition check, cross-GPU roofline model, and its out-of-sample test on the RTX 4090 |
| `analysis/tcq_demo.py` | Section 2.3: bitshift trellis vs. scalar quantization on Gaussian data (numpy) |
| `analysis/incoherence_ablation.py` | Section 2.3: rotation × quantizer ablation on a synthetic heavy-tailed matrix (numpy) |
| `analysis/make_figures.py` | Draws every figure |
| `analysis/out/` | JSON outputs of the two analysis scripts |
| `eval/` | Q3 downstream evaluation (ARC-Challenge, GSM8K); results of the RTX 4090 run in `eval/results/rtx4090/` |
| `cloud/` | one-command runner for a rented GPU (evals, kernels, sweep) while the cluster is down; see `cloud/README.md` |
| `tools/render.py` | HTML → PDF for poster and report (headless Edge or Chrome) |
| `tools/pdf2png.ps1` | Windows only: rasterize PDF pages to PNG for a visual check |
| `DISCUSSION.md` | Open questions for the team (in Chinese) |

## Rebuild everything (CPU only, about 3 minutes)

```bash
pip install numpy matplotlib pypdf            # pypdf is optional (page counts)
python final/analysis/perf_model.py
python final/analysis/tcq_demo.py
python final/analysis/incoherence_ablation.py
python final/analysis/make_figures.py
python final/tools/render.py all              # poster, report, slides; needs Edge or Chrome
```

## Run the pending experiments (Explorer)

```bash
sbatch final/eval/downstream.sbatch                                            # Q3: ARC-C + GSM8K, all configs
sbatch --gres=gpu:h200:1 --export=ALL,TAG=h200,CONCURRENCIES=1 stage2/sbatch/sweep_all.sbatch   # tests the H200 prediction
```

After the H200 run, `analysis/data.sweep("h200")` loads the results. Compare them with the prediction in
`analysis/out/perf_model.json` (`predictions["H200"]`: QTIP 2-bit at 0.58–0.88× BF16 at batch 1).

## Editing

- The poster size is set by `@page` and the `main` grid in `poster/poster.html`. Check that it still fits
  on one page after edits (`render.py` prints the page count).
- Figures read only `analysis/data.py` and `analysis/out/*.json`. Change data there, not in the figures.
- Colours: BF16 gray `#6b6b6b`, AWQ orange `#f47230`, QTIP blue ramp 4/3/2-bit `#84b9f3` / `#257de0` /
  `#0f4a96`. The set passes colour-vision-deficiency separation checks, and the figures carry direct labels.
