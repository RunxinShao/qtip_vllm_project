"""Check downloaded model files against the checksums the HuggingFace hub publishes.

    python final/cloud/verify_models.py <out.json> <repo> <local_dir> [<repo> <local_dir> ...]

Large (LFS) files are checked by SHA-256 and small files by git blob id. Files missing locally are
skipped, because a partial download (for example `--include "*.json"`) is allowed. The hub commit of
every repo is written to out.json, so the exact weights can be named in the report.
Run it before scripts/prepare_models.py, which rewrites some small JSON files on purpose.
Exits 1 if any file does not match.
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_oid(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    out, args = sys.argv[1], sys.argv[2:]
    assert args and len(args) % 2 == 0, __doc__
    api = HfApi()
    record, jobs = {}, []
    for repo, local in zip(args[::2], args[1::2]):
        info = api.model_info(repo, files_metadata=True)
        record[repo] = {"commit": info.sha, "local_dir": local, "files": 0, "bytes": 0, "mismatches": 0}
        for s in info.siblings:
            path = os.path.join(local, s.rfilename)
            if not os.path.isfile(path):
                continue
            if s.lfs is not None:
                jobs.append((repo, path, "sha256", s.lfs.sha256, s.lfs.size))
            elif s.blob_id:
                jobs.append((repo, path, "git", s.blob_id, s.size))

    def check(job):
        repo, path, kind, want, size = job
        got = sha256(path) if kind == "sha256" else git_oid(path)
        return job, got == want, os.path.getsize(path)

    bad = 0
    with ThreadPoolExecutor(8) as pool:
        for (repo, path, kind, want, size), ok, nbytes in pool.map(check, jobs):
            record[repo]["files"] += 1
            record[repo]["bytes"] += nbytes
            if not ok:
                bad += 1
                record[repo]["mismatches"] += 1
                print(f"[MISMATCH] {path} ({kind})", flush=True)
    for repo, r in record.items():
        tag = "[ok]" if r["mismatches"] == 0 else f"[{r['mismatches']} MISMATCHED]"
        print(f"{tag} {repo} @ {r['commit'][:10]}: {r['files']} files, {r['bytes'] / 1e9:.2f} GB checked")
    json.dump(record, open(out, "w"), indent=2)
    if bad:
        print(f"{bad} file(s) do not match the hub checksums")
        sys.exit(1)


if __name__ == "__main__":
    main()
