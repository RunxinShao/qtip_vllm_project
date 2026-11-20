"""在 vLLM 里算 perplexity（teacher forcing）。

关键技巧：vLLM 是推理引擎，没有"算 loss"的接口；但 SamplingParams(prompt_logprobs=k) 会返回
prompt 里每个位置上"真实 token"的 log 概率 log p(x_t | x_<t)。perplexity 只需要这个：

    PPL = exp( - 1/N * Σ_t log p(x_t | x_<t) )

为了与 QTIP 官方 eval_ppl.py 逐项可比：
  * 输入是 dump_ppl_tokens.py 存下的同一份 token 窗口（seqlen=8192，不重叠）；
  * 每个窗口的第 0 个位置没有前文，不计入（官方代码同样用 logits[:-1] 预测 labels[1:]）；
  * 先算每个窗口的平均 NLL，再对窗口取平均，最后 exp（与官方代码一致）。

用法：python stage1/ppl_vllm.py --model $M_BF16 --name bf16 --tokens $WORK/ppl_tokens/vllm_env
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokens", required=True, help="dump_ppl_tokens.py 的输出目录")
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--datasets", default="wikitext2,c4")
    ap.add_argument("--out", default="stage1/results/ppl")
    ap.add_argument("--max-windows", type=int, default=0, help="调试用：只跑前 N 个窗口")
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        tokenizer=os.environ["TOKENIZER_DIR"],
        max_model_len=args.seqlen + 8,
        gpu_memory_utilization=0.85,
        max_num_seqs=4,                 # prompt logprobs 要为每个位置算整张 128k 词表的 log_softmax，别一次塞太多
        enable_prefix_caching=False,    # 每个窗口都应该从头完整算一遍
        seed=0,
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)

    result = {"name": args.name, "model": args.model, "seqlen": args.seqlen, "backend": "vllm"}
    import vllm
    result["vllm_version"] = vllm.__version__
    for ds in args.datasets.split(","):
        windows = torch.load(Path(args.tokens) / f"{ds}_{args.seqlen}.pt")
        if args.max_windows:
            windows = windows[: args.max_windows]
        prompts = [TokensPrompt(prompt_token_ids=w.tolist()) for w in windows]
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        per_window = []
        for w, o in zip(windows.tolist(), outs):
            plp = o.prompt_logprobs            # list，长度 = seqlen；plp[0] 是 None
            nll = [-plp[t][w[t]].logprob for t in range(1, len(w))]
            per_window.append(sum(nll) / len(nll))
        avg = sum(per_window) / len(per_window)
        result[ds] = {"ppl": math.exp(avg), "avg_nll": avg, "num_windows": len(per_window),
                      "seconds": round(time.time() - t0, 1)}
        print(f"[{args.name}] {ds} perplexity: {math.exp(avg):.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"vllm_{args.name}_ctx{args.seqlen}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
