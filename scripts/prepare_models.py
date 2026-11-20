"""统一 tokenizer + 让 QTIP 官方评测脚本不再访问 gated 的 meta-llama 仓库。

问题：QTIP 的 eval_ppl.py 用 config.json 里的 `_name_or_path`
（= "meta-llama/Meta-Llama-3.1-8B-Instruct"，gated）去加载 tokenizer，没有 HF 权限就会报错。

做法：
1. 从 relaxml/...-QTIP-2Bit 仓库拿 tokenizer.json —— 它与 meta 官方 tokenizer.json 的 git oid 完全相同
   （5cc5f00a5b203e90a27a3bd60d1ec393b07971e8），是逐字节一致的官方 tokenizer。
2. 放进一个独立目录 llama31-official-tokenizer/，作为全项目唯一的 tokenizer。
3. 把三个 QTIP 模型 config.json 的 `_name_or_path` 改成这个目录；同时把基座目录里 unsloth 的
   tokenizer 文件替换成官方版本，这样 BF16 / QTIP 走的是完全相同的 tokenizer。

用法（环境 A 或 B 均可）：python scripts/prepare_models.py
"""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

M = Path(os.environ["MODELS"])
TOK = Path(os.environ["TOKENIZER_DIR"])
QTIP_DIRS = [Path(os.environ[k]) for k in ("M_QTIP2", "M_QTIP3", "M_QTIP4")]
BF16 = Path(os.environ["M_BF16"])
OFFICIAL_TOKENIZER_GIT_OID = "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8"


def git_blob_oid(path: Path) -> str:
    """git 的 blob 哈希 = sha1("blob <size>\\0" + 内容)。HF 非 LFS 文件的 oid 就是它。"""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    src = Path(os.environ["M_QTIP2"])
    oid = git_blob_oid(src / "tokenizer.json")
    assert oid == OFFICIAL_TOKENIZER_GIT_OID, f"tokenizer.json oid 不符: {oid}"
    print(f"[ok] tokenizer.json git oid = {oid}（与 meta 官方一致）")

    TOK.mkdir(parents=True, exist_ok=True)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(src / f, TOK / f)
    shutil.copy2(BF16 / "config.json", TOK / "config.json")  # AutoTokenizer 有时需要 config 判断类型

    # 基座：换成官方 tokenizer，删掉 unsloth 额外加的 special_tokens_map（它改了 pad token）
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(TOK / f, BF16 / f)
    stm = BF16 / "special_tokens_map.json"
    if stm.exists():
        stm.unlink()
    print(f"[ok] {BF16.name}: tokenizer 换成官方版本")

    for d in QTIP_DIRS:
        cfg_path = d / "config.json"
        cfg = json.loads(cfg_path.read_text())
        bak = d / "config.orig.json"
        if not bak.exists():
            shutil.copy2(cfg_path, bak)
        cfg["_name_or_path"] = str(TOK)
        cfg_path.write_text(json.dumps(cfg, indent=2))
        for f in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(TOK / f, d / f)
        print(f"[ok] {d.name}: _name_or_path -> {TOK}；quip_params = {cfg['quip_params']}")

    # 记录每个模型目录的大小，后面算 bits per weight 用
    out = subprocess.run(["du", "-sb"] + [str(p) for p in sorted(M.iterdir()) if p.is_dir()],
                         capture_output=True, text=True).stdout
    print(out)


if __name__ == "__main__":
    main()
