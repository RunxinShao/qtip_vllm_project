"""Q3 downstream accuracy inside vLLM: ARC-Challenge (log-likelihood multiple choice) and GSM8K
(few-shot generation), for any checkpoint vLLM can load, including QTIP on our branch.

Why not lm-evaluation-harness: the project's vLLM environment (vLLM 0.32, transformers 5.x) has no
lm_eval, and installing it would risk changing pinned dependencies. This script follows the
lm-eval task definitions closely (prompts, metrics, answer extraction) using only vLLM and the
`datasets` package already in that environment. Differences from lm-eval are listed in README.md.

    python final/eval/downstream.py --model $M_QTIP2 --name qtip2 [--tasks arc_challenge,gsm8k] [--limit N]
    python final/eval/downstream.py --selftest      # checks the scoring logic, no GPU or vLLM needed
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"

# ---------------------------------------------------------------- ARC-Challenge (lm-eval arc_challenge)


def arc_requests(doc):
    """Context and continuations as in lm-eval: 'Question: q\\nAnswer:' + ' choice'."""
    ctx = f"Question: {doc['question']}\nAnswer:"
    conts = [" " + c for c in doc["choices"]["text"]]
    gold = doc["choices"]["label"].index(doc["answerKey"])
    return ctx, conts, gold


def arc_score(loglik, conts, gold):
    """acc: argmax of summed log-likelihood; acc_norm: argmax of log-likelihood per byte."""
    pred = max(range(len(conts)), key=lambda i: loglik[i])
    pred_norm = max(range(len(conts)), key=lambda i: loglik[i] / len(conts[i].encode("utf-8")))
    return {"acc": float(pred == gold), "acc_norm": float(pred_norm == gold)}


# ---------------------------------------------------------------- GSM8K (lm-eval gsm8k, 5-shot)

GSM_STOP = ["Question:", "</s>", "<|im_end|>", "<|eot_id|>"]
STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def gsm_prompt(doc, shots):
    parts = [f"Question: {s['question']}\nAnswer: {s['answer']}" for s in shots]
    parts.append(f"Question: {doc['question']}\nAnswer:")
    return "\n\n".join(parts)


def _norm(s):
    s = s.strip()
    s = re.sub(r"(?s).*#### ", "", s)
    s = s.replace(",", "").replace("$", "")
    return re.sub(r"\.$", "", s).strip()


def gsm_score(completion, answer):
    gold = _norm(answer.split("####")[-1])
    m = STRICT.search(completion)
    strict = _norm(m.group(1)) if m else "[invalid]"
    flex_all = FLEX.findall(completion)
    flex = _norm([g for g in flex_all[-1] if g][0]) if flex_all else "[invalid]"
    return {"exact_match_strict": float(strict == gold), "exact_match_flexible": float(flex == gold),
            "pred_strict": strict, "pred_flexible": flex, "gold": gold}


# ---------------------------------------------------------------- runner


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def stderr(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def run_arc(llm, tok, docs, sp_logprob):
    from vllm.inputs import TokensPrompt
    prompts, index = [], []
    for d_i, doc in enumerate(docs):
        ctx, conts, _ = arc_requests(doc)
        ctx_ids = tok.encode(ctx)                         # with BOS, like lm-eval for Llama
        for c_i, cont in enumerate(conts):
            cont_ids = tok.encode(cont, add_special_tokens=False)
            prompts.append(TokensPrompt(prompt_token_ids=ctx_ids + cont_ids))
            index.append((d_i, c_i, len(ctx_ids), cont_ids))
    outs = llm.generate(prompts, sp_logprob)
    loglik = [[0.0] * len(d["choices"]["text"]) for d in docs]
    for (d_i, c_i, n_ctx, cont_ids), o in zip(index, outs):
        plp = o.prompt_logprobs
        loglik[d_i][c_i] = sum(plp[n_ctx + j][t].logprob for j, t in enumerate(cont_ids))
    rows = []
    for doc, ll in zip(docs, loglik):
        _, conts, gold = arc_requests(doc)
        rows.append({"id": doc["id"], "loglik": ll, "gold": gold, **arc_score(ll, conts, gold)})
    return rows


def run_gsm(llm, docs, shots, sp_gen):
    outs = llm.generate([gsm_prompt(d, shots) for d in docs], sp_gen)
    rows = []
    for i, (doc, o) in enumerate(zip(docs, outs)):
        text = o.outputs[0].text
        rows.append({"idx": i, "completion": text, **gsm_score(text, doc["answer"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--tasks", default="arc_challenge,gsm8k")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N documents per task")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.model and a.name):
        ap.error("--model and --name are required")

    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    import vllm

    # EVAL_GPU_UTIL: 0.85 leaves headroom on an 80 GB A100; a 24 GB card needs 0.90 to fit BF16 + KV cache.
    llm = LLM(model=a.model, tokenizer=os.environ.get("TOKENIZER_DIR", a.model), max_model_len=4096,
              gpu_memory_utilization=float(os.environ.get("EVAL_GPU_UTIL", "0.85")), max_num_seqs=32,
              enable_prefix_caching=False, seed=0)
    tok = llm.get_tokenizer()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    result = {"name": a.name, "model": a.model, "vllm_version": vllm.__version__,
              "gpu": torch.cuda.get_device_name(), "tasks": {}}
    for task in a.tasks.split(","):
        t0 = time.time()
        if task == "arc_challenge":
            docs = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
            docs = docs[: a.limit] if a.limit else docs
            rows = run_arc(llm, tok, docs, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1))
            metrics = {k: mean([r[k] for r in rows]) for k in ("acc", "acc_norm")}
            metrics.update({k + "_stderr": stderr([r[k] for r in rows]) for k in ("acc", "acc_norm")})
        elif task == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main")
            shots = list(ds["train"])[: a.shots]               # fixed first-N shots (see README)
            docs = list(ds["test"])
            docs = docs[: a.limit] if a.limit else docs
            rows = run_gsm(llm, docs, shots, SamplingParams(max_tokens=256, temperature=0.0, stop=GSM_STOP))
            keys = ("exact_match_strict", "exact_match_flexible")
            metrics = {k: mean([r[k] for r in rows]) for k in keys}
            metrics.update({k + "_stderr": stderr([r[k] for r in rows]) for k in keys})
        else:
            raise SystemExit(f"unknown task {task}")
        metrics.update({"n": len(rows), "seconds": round(time.time() - t0, 1)})
        result["tasks"][task] = metrics
        with open(out / f"{a.name}_{task}_samples.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[{a.name}] {task}: {json.dumps(metrics)}", flush=True)
    (out / f"{a.name}.json").write_text(json.dumps(result, indent=2))


def selftest():
    doc = {"id": "x", "question": "What is 2+2?", "answerKey": "B",
           "choices": {"text": ["no", "the number four", "a much longer wrong answer"], "label": ["A", "B", "C"]}}
    ctx, conts, gold = arc_requests(doc)
    assert ctx == "Question: What is 2+2?\nAnswer:" and conts[1] == " the number four" and gold == 1
    # Summed log-likelihood prefers the short wrong answer; per-byte normalization the longer right one.
    s = arc_score([-3.0, -4.0, -30.0], conts, gold)
    assert s == {"acc": 0.0, "acc_norm": 1.0}, s
    ans = "Natalia sold 48/2 = 24 clips in May.\n#### 1,072"
    assert gsm_score("so the total is 1072.\n#### 1072", ans)["exact_match_strict"] == 1.0
    assert gsm_score("She has $1,072.", ans)["exact_match_flexible"] == 1.0
    r = gsm_score("The answer is 1070", ans)
    assert r["exact_match_strict"] == 0.0 and r["pred_strict"] == "[invalid]" and r["exact_match_flexible"] == 0.0
    shots = [{"question": "q1", "answer": "a1\n#### 1"}]
    assert gsm_prompt({"question": "q2"}, shots) == "Question: q1\nAnswer: a1\n#### 1\n\nQuestion: q2\nAnswer:"
    print("selftest passed")


if __name__ == "__main__":
    main()
