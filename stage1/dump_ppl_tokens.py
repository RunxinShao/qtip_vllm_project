"""把 perplexity 评测用的 token 流保存下来，让所有后端（QTIP 仓库 / vLLM）吃到完全相同的输入。

直接复用 QTIP 官方的 lib/utils/gptq_data_utils.get_test_tokens（它又来自 GPTQ 原始仓库），
所以切分方式与论文完全一致：
  wikitext2: test split 全部文本用 "\\n\\n" 拼接后一次性 tokenize（开头只有一个 BOS）
  c4:        validation 前 1100 篇用空格拼接，截断到 256*seqlen 个 token
然后按 seqlen 切成不重叠的窗口，丢掉最后不足一个窗口的尾巴。

用法：python stage1/dump_ppl_tokens.py --out $WORK/ppl_tokens/qtip_env --seqlen 8192
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

# 直接按文件路径加载 QTIP 官方的 gptq_data_utils.py。
# 不能写 `from lib.utils import gptq_data_utils`：那会先执行 lib/utils/__init__.py，
# 它会 import QTIP 的全部工具（glog、fast_hadamard_transform……），vLLM 环境里没有这些包。
# gptq_data_utils.py 本身只依赖 numpy / torch / datasets / transformers，两个环境都能跑。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "gptq_data_utils", os.path.join(os.environ["QTIP_REPO"], "lib/utils/gptq_data_utils.py"))
gptq_data_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gptq_data_utils)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--tokenizer", default=os.environ["TOKENIZER_DIR"])
    ap.add_argument("--datasets", default="wikitext2,c4")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = {}
    for name in args.datasets.split(","):
        tok = gptq_data_utils.get_test_tokens(name, seed=0, seqlen=args.seqlen, model=args.tokenizer)
        n = tok.numel() // args.seqlen
        windows = tok[0, : n * args.seqlen].view(n, args.seqlen).to(torch.int32).contiguous()
        torch.save(windows, out / f"{name}_{args.seqlen}.pt")
        sha = hashlib.sha256(windows.numpy().tobytes()).hexdigest()
        meta[name] = {"total_tokens": tok.numel(), "num_windows": n, "seqlen": args.seqlen, "sha256": sha}
        print(name, meta[name], flush=True)
    (out / f"meta_{args.seqlen}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
