# Running the missing experiments on a rented GPU

Explorer went down on 2026-12-14, before the Q3 accuracy runs and the extra GPU measurements.
These scripts run all of them on a single rented Linux GPU machine with one command. They use the
same environment, vLLM branch, models and scripts as on Explorer.

| File | Runs on | Purpose |
|---|---|---|
| `run_all.sh` | the GPU machine | environment, qtip branch, models, then evals, kernels, sweep, then a results tarball |
| `verify_models.py` | the GPU machine | checks every downloaded model file against the hub's SHA-256 checksums |
| `cloud.sh` | the laptop (Git Bash, macOS, Linux) | `keygen`, `push`, `start`, `status`, `fetch`, `shell` |

## What machine to rent

- **GPU:** compute capability 8.0 or higher, because `QTIPConfig.get_min_capability()` is 80.
  - Works: RTX 3090, RTX 4090, A10, L4, L40S, A100, H100, H200.
  - Does not work: T4, V100, P100.
- **GPU memory:** at least 24 GB to include BF16, whose weights are 16.07 GB. Smaller cards skip BF16 automatically.
- **Disk:** 100 GB. The environment is about 12 GB and the models about 36 GB.
- **Driver:** must support CUDA 12.8 or newer (driver 570+). On Vast.ai, filter by "Max CUDA" of at least 12.8.
- **Image:** any Ubuntu image with SSH, for example the provider's PyTorch or CUDA template. The script
  installs its own Python 3.12 environment, so the image's Python and PyTorch are not used.

An RTX 4090 is the best value. It runs everything, including BF16. It is also one of the GPUs in our
model's prediction table that we have not measured: the model predicts QTIP 2-bit at 2.3–2.8× BF16 and
0.84–0.98× AWQ, so the run doubles as an out-of-sample test. On an H200, run only the speed phases:
`PHASES="kernels sweep"`.

## Steps

```bash
final/cloud/cloud.sh keygen                       # once; paste the printed public key into the provider
# rent the machine; the provider shows e.g. "ssh -p 41234 root@ssh5.vast.ai"
final/cloud/cloud.sh push   root@ssh5.vast.ai 41234
final/cloud/cloud.sh start  root@ssh5.vast.ai 41234
final/cloud/cloud.sh status root@ssh5.vast.ai 41234   # any time; the run survives disconnects
final/cloud/cloud.sh fetch  root@ssh5.vast.ai 41234   # any time; unpacks the results into this repo
```

When the run has finished and the results are fetched, **destroy the instance** in the provider's
console. On Vast.ai, a stopped instance keeps charging for its disk.

## What `run_all.sh` does

Each step runs once. Running the script again resumes after the last finished step, using marker files in `$WORK/done/`.

1. **preflight:** checks compute capability, driver version and disk space, and installs `git`, `curl` and `gcc` if they are missing. Triton needs a C compiler.
2. **env:** installs the exact Explorer package set `env/versions/env_vllm_freeze.txt` with uv (vLLM 0.32.0+cu129, torch 2.13.0+cu129, transformers 5.19.0). Any difference is recorded in `freeze_diff.txt`.
3. **overlay:** copies the four `vllm/` files changed by RunxinShao/vllm commit `47ebd7b` (v0.32.0 plus one commit) over a copy of the installed wheel, as `stage2/setup_dev_tree.sh` does. It then checks that `import vllm` resolves to that copy.
4. **models:** downloads the same repos as `scripts/download_models.sh`, without GPTQ. None of them are gated, so no HuggingFace token is needed. It then verifies every file against the hub's checksums, records each repo's hub commit in `model_revisions.json`, and runs `scripts/prepare_models.py`, which makes BF16 and QTIP use the same official tokenizer.
5. **smoke:** 20 questions on QTIP 2-bit, so a broken setup fails within minutes.
6. **evals:** `final/eval/downstream.py` (ARC-Challenge 0-shot, GSM8K 5-shot) for QTIP 2/3/4-bit, AWQ 4-bit and BF16. Results go to `final/eval/results/<tag>/`, and the table to `summary.md` there.
7. **kernels:** `stage2/bench_kernels.py` writes `stage2/results/kernels_<tag>.json`.
8. **sweep:** `stage1/sweep_serving.sh` with input 128 and output 512, as in stages 1–2. Results go to `stage2/results/<tag>/`. The default is `REPS=2` and `CONCURRENCIES="1 4 16 64"`. The KV probe uses a 24 GB budget, as stage 1 did on the A100.
9. **collect:** writes `results_<tag>_<time>.tar.gz` with all results and the environment records: GPU, driver, `nvidia-smi -q`, pip freeze, branch files and model revisions. `cloud.sh fetch` unpacks it into this repo.

`<tag>` comes from the GPU name, for example `rtx4090`, `h200` or `l4`.

**Time on an RTX 4090 (our run, 2026-12-15):** setup 10 min (environment 1 min, models 5 min, smoke test), evals 20 min,
kernels 9 min, sweep 73 min: under 2 h in total, about $1 on a Vast.ai 4090 at $0.47/hr.

**Knobs**, passed through by `cloud.sh start`:

| Variable | Default |
|---|---|
| `PHASES` | `"evals kernels sweep"` |
| `EVAL_CONFIGS`, `SWEEP_CONFIGS` | `"qtip2 bf16 awq4 qtip4 qtip3"` |
| `REPS` | `2` |
| `CONCURRENCIES` | `"1 4 16 64"` |
| `TAG` | from the GPU name |
| `EVAL_GPU_UTIL` | 0.90 on cards of 32 GB or less, otherwise 0.85 |

## Reporting

Name the GPU, the provider and the date in the report. The tarball records the GPU, driver, packages
and model revisions. Per-question outputs are kept (`*_samples.jsonl`), so any accuracy number can be
traced back to individual completions.
