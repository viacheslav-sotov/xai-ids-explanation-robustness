"""Independent audit of a P1 run from its stored per-row outputs only (the official file is never reopened).

    python experiments/run_guarded.py experiments/unsw_v3_official_test_audit.py <run dir>

Recomputes every point endpoint with scikit-learn, the Wilson intervals with its own formula, per-category recall,
the duplicate-status split, and the bootstrap intervals (same seed and resampling scheme, but scikit-learn metrics
with sample weights), and checks the hashes in the manifest. Writes audit.json into the run folder.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

run = Path(sys.argv[1])
H = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
txt = (run / "metrics.json").read_text(encoding="utf-8")
M = json.loads(txt)
out = {"metrics_hash_ok": hashlib.sha256(txt.encode("utf-8")).hexdigest() == man["metrics_sha256"],
       "rowlevel_hashes_ok": all(H(run / "rowlevel" / n) == h for n, h in man["rowlevel_sha256"].items())}
R = pd.read_csv(run / "rowlevel" / "predictions.csv.gz")
y = R["label"].to_numpy()
z = norm.ppf(0.975)


def wil(k, n):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def close(a, b, tol=1e-6):
    if isinstance(a, list):
        return all(close(x, y2, tol) for x, y2 in zip(a, b))
    return (a is None and b is None) or abs(a - b) <= tol


keys = [c[3:] for c in R.columns if c.startswith("p__")]
checks, mism = {}, []
for k in keys:
    p, pr = R[f"p__{k}"].to_numpy(), R[f"pred__{k}"].to_numpy()
    m = M["models"][k]
    tp = int(((y == 1) & (pr == 1)).sum()); fp = int(((y == 0) & (pr == 1)).sum())
    fn = int(((y == 1) & (pr == 0)).sum()); tn = int(((y == 0) & (pr == 0)).sum())
    own = {"f1": f1_score(y, pr), "precision": tp / (tp + fp), "recall": tp / (tp + fn), "fpr": fp / (fp + tn),
           "accuracy": (tp + tn) / len(y), "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
           "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    for name, v in own.items():
        if not close(v, m[name], 1e-6):
            mism.append(f"{k}:{name}")
    if m["confusion"] != {"tp": tp, "fp": fp, "fn": fn, "tn": tn}:
        mism.append(f"{k}:confusion")
    for name, (a, b) in {"recall_wilson95": (tp, tp + fn), "precision_wilson95": (tp, tp + fp),
                         "fpr_wilson95": (fp, fp + tn), "accuracy_wilson95": (tp + tn, len(y))}.items():
        if not close(wil(a, b), m[name], 2e-6):
            mism.append(f"{k}:{name}")
    for c, v in m["recall_by_category"].items():
        mask = (R["attack_cat"].to_numpy() == c) & (y == 1)
        if v["detected"] != int(pr[mask].sum()) or v["n"] != int(mask.sum()):
            mism.append(f"{k}:category:{c}")
    for name, mask in (("seen", R["seen_in_training_side"].to_numpy()), ("unseen", ~R["seen_in_training_side"].to_numpy())):
        if M["models"][k]["by_duplicate_status"][name]["rows"] != int(mask.sum()) or \
                M["models"][k]["by_duplicate_status"][name]["confusion"]["tp"] != int(((y == 1) & (pr == 1) & mask).sum()):
            mism.append(f"{k}:dup:{name}")
out["point_mismatches"] = mism
# bootstrap with scikit-learn metrics and weights (same seed and resampling scheme)
rng = np.random.default_rng(M["bootstrap"]["seed"])
n, B = len(y), M["bootstrap"]["n_boot"]
st = {k: {"f1": [], "roc_auc": [], "pr_auc": [], "recall": [], "fpr": []} for k in keys}
for _ in range(B):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    for k in keys:
        p, pr = R[f"p__{k}"].to_numpy(), R[f"pred__{k}"].to_numpy()
        tp = np.sum(w * (y == 1) * (pr == 1)); fp = np.sum(w * (y == 0) * (pr == 1))
        fn = np.sum(w * (y == 1) * (pr == 0)); tn = np.sum(w * (y == 0) * (pr == 0))
        st[k]["f1"].append(f1_score(y, pr, sample_weight=w))
        st[k]["recall"].append(tp / (tp + fn)); st[k]["fpr"].append(fp / (fp + tn))
        st[k]["roc_auc"].append(roc_auc_score(y, p, sample_weight=w))
        st[k]["pr_auc"].append(average_precision_score(y, p, sample_weight=w))
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
bm = []
for k in keys:
    for name in ("f1", "roc_auc", "pr_auc"):
        if not close(ci(st[k][name]), M["models"][k]["bootstrap95"][name], 2e-6):
            bm.append(f"{k}:{name}")
for fam, d in M["ttl_comparison_full42_minus_no_ttl39"].items():
    for name, v in d.items():
        diff = np.array(st[f"{fam}|full42"][name]) - np.array(st[f"{fam}|no_ttl39"][name])
        if not close(ci(diff), v["ci95"], 2e-6):
            bm.append(f"{fam}:paired:{name}")
out["bootstrap_mismatches"] = bm
out["models_checked"] = len(keys)
out["all_checks_pass"] = out["metrics_hash_ok"] and out["rowlevel_hashes_ok"] and not mism and not bm and len(keys) == 8
(run / "audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1))
