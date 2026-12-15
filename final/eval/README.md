# Q3: downstream task accuracy

Perplexity (Table 2 of the report) is only a proxy. These scripts measure task accuracy for every
configuration inside the same vLLM build, so QTIP is evaluated through our implementation.

| File | Purpose |
|---|---|
| `downstream.py` | ARC-Challenge (0-shot, log-likelihood multiple choice) and GSM8K (5-shot, greedy generation) via vLLM's offline API |
| `downstream.sbatch` | Runs BF16, AWQ 4-bit, QTIP 4/3/2-bit in one job on one A100, then writes `results/summary.md` |
| `summarize.py` | Markdown table with standard errors from `results/*.json` |

```bash
python final/eval/downstream.py --selftest                       # scoring logic, no GPU needed
sbatch --export=ALL,CONFIGS=qtip2,LIMIT=20 final/eval/downstream.sbatch   # smoke test (minutes)
sbatch final/eval/downstream.sbatch                               # full run
```

Without a cluster, `final/cloud/run_all.sh` runs the same evaluation on one rented GPU and writes to
`final/eval/results/<gpu-tag>/` (see `final/cloud/README.md`). Outputs of the sbatch job go to `final/eval/results/`: `<config>.json` (metrics) and `<config>_<task>_samples.jsonl`
(per-question log-likelihoods or completions, for inspection).

## Why not lm-evaluation-harness directly

The project's vLLM environment (`$ENV_VLLM`: vLLM 0.32, transformers 5.19, datasets 5.2) has no
`lm_eval`. The QTIP environment has lm_eval 0.4.4, but with torch 2.4 and without our vLLM branch.
Installing lm_eval into `$ENV_VLLM` could change pinned dependencies. `downstream.py` therefore follows
the lm-eval task definitions but needs no new packages.

## Same as lm-eval

- **ARC-Challenge** (`allenai/ai2_arc`, `ARC-Challenge`, test split, 1,172 questions). The context is
  `Question: {q}\nAnswer:` and each continuation is `" " + choice`. The metrics are `acc` (largest summed
  log-likelihood) and `acc_norm` (largest log-likelihood per UTF-8 byte of the continuation).
- **GSM8K** (`openai/gsm8k`, `main`, test split, 1,319 problems). Few-shot blocks are
  `Question: {q}\nAnswer: {solution}`, separated by blank lines, with greedy decoding up to 256 tokens. Generation
  stops at `Question:`, `</s>`, `<|im_end|>`, or `<|eot_id|>`. Answers are extracted two ways: `strict` uses
  `#### (number)` and `flexible` uses the last number in the completion. Commas, `$` and a trailing period are
  ignored.

## Differences from lm-eval (state these in the report if the numbers are used)

- The GSM8K few-shot examples are the **first 5 training problems**. lm-eval samples 5 with a fixed seed.
- The context and continuation are tokenized separately (`ctx + cont`), which is lm-eval's default for
  causal LMs.
- No chat template is applied, matching lm-eval's default for `gsm8k` and `arc_challenge`.
- Context length is 4,096. ARC prompts are under 200 tokens and GSM8K 5-shot prompts under 1,500.

Because of these differences, compare configurations with each other, not with numbers published by
others.
