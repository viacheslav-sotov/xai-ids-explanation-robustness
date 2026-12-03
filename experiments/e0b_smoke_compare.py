"""E0-B preflight run: compare a 2-flow run in one shard with the same flows in two shards (merged).

    python experiments/run_guarded.py experiments/e0b_smoke_compare.py <single shard dir> <merged dir> <out json>

Every summary / noise_bands / per_seed file must contain identical rows (order-independent, exact values), and the
explanation caches must hold identical weights for identical keys.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

VARIANTS = [f"{m}_{fs}" for fs in ("full42", "no_ttl39") for m in ("random_forest", "xgboost", "mlp")] + \
           ["logistic_regression_full42", "logistic_regression_no_ttl39"]


def rows(path):
    df = pd.read_csv(path, float_precision="round_trip", dtype=str, keep_default_na=False)
    return sorted(df.to_csv(index=False, header=False, lineterminator="\n").splitlines()), list(df.columns)


def cache(paths):
    out = {}
    for p in paths:
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            out[r["key"]] = hashlib.sha256(json.dumps(r["weights"], sort_keys=True).encode()).hexdigest()
    return out


def main(single, merged, out):
    single, merged = Path(single), Path(merged)
    res = {"files": {}}
    for v in VARIANTS:
        for kind in ("summary", "noise_bands", "per_seed"):
            a, ca = rows(single / f"{kind}_{v}.csv")
            b, cb = rows(merged / f"{kind}_{v}.csv")
            res["files"][f"{kind}_{v}"] = {"rows": len(a), "identical": a == b and ca == cb}
    shards = [Path(s) for s in json.loads((merged / "merge.json").read_text(encoding="utf-8"))["shards"]]
    c1 = cache([single / "explanations_cache.jsonl"])
    c2 = cache([Path(__file__).resolve().parents[1] / s / "explanations_cache.jsonl" for s in shards])
    res["cache"] = {"single_keys": len(c1), "sharded_keys": len(c2), "same_keys": set(c1) == set(c2),
                    "same_weights": all(c1[k] == c2.get(k) for k in c1)}
    res["passed"] = all(f["identical"] for f in res["files"].values()) and res["cache"]["same_keys"] and res["cache"]["same_weights"]
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"passed": res["passed"], "cache": res["cache"], "files_identical": sum(f["identical"] for f in res["files"].values()),
                      "files": len(res["files"])}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
