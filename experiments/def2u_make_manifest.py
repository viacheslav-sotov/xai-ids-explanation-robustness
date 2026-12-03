"""Write results/v3_runs_def2u/d2u_file_manifest.json: SHA-256 and size of every file of the DEF-2-U runs (read-only on the runs).
Large or numerous files (held-out cache, 540 task files) stay local; in_git marks what is committed."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
BASE = R / "results" / "v3_runs_def2u"
RUNS = ("d2u_20261125_154044", "d2u_smoke_20261125_153308")
LOCAL_ONLY = ("heldout_cache.jsonl", "tasks/")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = {}
for run in RUNS:
    for p in sorted((BASE / run).rglob("*")):
        if p.is_file():
            rel = p.relative_to(BASE).as_posix()
            inner = p.relative_to(BASE / run).as_posix()
            files[rel] = {"bytes": p.stat().st_size, "sha256": sha(p),
                          "in_git": run == RUNS[0] and not any(inner == x or inner.startswith(x) for x in LOCAL_ONLY)}
out = {"note": "paths relative to results/v3_runs_def2u; files with in_git false are kept locally only (held-out cache, task files, smoke run)",
       "files": files}
(BASE / "d2u_file_manifest.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print(len(files), sum(v["in_git"] for v in files.values()))
