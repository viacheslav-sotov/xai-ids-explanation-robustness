"""P1: the single predeclared evaluation of the eight pinned models on the official UNSW-NB15 test partition (D10).

Protocol: docs/validation_protocols_v1.md, P1 (approved Nov 20, 2026, decisions V-1, V-2, V-4).

    python experiments/unsw_v3_official_test.py --official                     # THE single real run (not via run_guarded)
    python experiments/run_guarded.py experiments/unsw_v3_official_test.py --stand-in <csv> --stand-in-sha256 <hex>

Real run (--official):
  - refuses if the official-test guard is already installed in this process, or if results/v3_official_test/ already
    holds any run (single use); writes ATTEMPT.json before the file is opened;
  - loads and verifies the eight pinned models and the v3 training side BEFORE touching the file;
  - opens data/raw/UNSW_NB15_training-set.csv exactly once (read-only, binary), hashes the bytes, compares with the
    recorded SHA-256, and immediately installs the standard guard, so this process cannot open it again;
    on a mismatch it stops before parsing;
  - parses the bytes from memory and computes only the predeclared endpoints.
Stand-in run (--stand-in): the same code path on a stand-in CSV (never the official file), with outputs under
results/v3_prep/official_test_dryrun/. It runs under run_guarded, so the official file stays locked.

Outputs: metrics.json and manifest.json (committed); rowlevel/ with per-row predictions and feature vectors
(hashed in the manifest; NOT committed to Git, decision V-4).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.unsw import official_test_lock as lock  # noqa: E402

OFFICIAL_FILE = ROOT / "data" / "raw" / "UNSW_NB15_training-set.csv"   # names swapped: this is the official TEST partition
EXPECTED_SHA256 = "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"
EXPECTED_ROWS = 82_332
OUT_ROOT = ROOT / "results" / "v3_official_test"
DRYRUN_ROOT = ROOT / "results" / "v3_prep" / "official_test_dryrun"
MODELS = ("random_forest", "xgboost", "mlp", "logistic_regression")
FEATURE_SETS = ("full42", "no_ttl39")
BOOT_SEED, N_BOOT = 8101, 2000
Z = 1.959964
RUNNER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class OfficialTestStop(SystemExit):
    pass


OPEN_COUNT = {"official": 0}


def _count_official_opens(event: str, args) -> None:
    """Counts every attempt to open the official file in this process (the guard, installed after the read,
    then refuses any further attempt; refused attempts are counted too)."""
    if event == "open" and args and not isinstance(args[0], int):
        try:
            name = Path(str(args[0])).name.lower()
        except Exception:
            return
        if name == OFFICIAL_FILE.name.lower():
            OPEN_COUNT["official"] += 1


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def score_groups(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct scores in descending order and each row's group index (ties share a group)."""
    uniq, inv = np.unique(-scores, return_inverse=True)
    return -uniq, inv


def weighted_auc_ap(inv: np.ndarray, n_groups: int, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """ROC-AUC (ties count 1/2) and average precision (sklearn's step definition), with row weights w."""
    pos = np.bincount(inv, weights=w * y, minlength=n_groups)
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_groups)
    P, N = pos.sum(), neg.sum()
    cpos = np.cumsum(pos)
    before = cpos - pos
    auc = float(np.sum(neg * (before + pos / 2.0)) / (P * N))
    tp, fp = cpos, np.cumsum(neg)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = tp / P
    ap = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    return auc, ap


def confusion(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> dict:
    w = np.ones(len(y)) if w is None else w
    tp = float(np.sum(w * (y == 1) * (pred == 1)))
    fp = float(np.sum(w * (y == 0) * (pred == 1)))
    fn = float(np.sum(w * (y == 1) * (pred == 0)))
    tn = float(np.sum(w * (y == 0) * (pred == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rates(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr, "accuracy": (tp + tn) / (tp + fp + fn + tn),
            "balanced_accuracy": (rec + (1 - fpr)) / 2}


def point_endpoints(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    c = confusion(y, pred)
    r = rates(c)
    vals, inv = score_groups(proba)
    auc, ap = weighted_auc_ap(inv, len(vals), y, np.ones(len(y)))
    i = {k: int(v) for k, v in c.items()}
    return {**{k: round(v, 6) for k, v in r.items()}, "roc_auc": round(auc, 6), "pr_auc": round(ap, 6), "confusion": i,
            "recall_wilson95": wilson(i["tp"], i["tp"] + i["fn"]), "precision_wilson95": wilson(i["tp"], i["tp"] + i["fp"]),
            "fpr_wilson95": wilson(i["fp"], i["fp"] + i["tn"]), "accuracy_wilson95": wilson(i["tp"] + i["tn"], len(y))}


def bootstrap(y: np.ndarray, probas: dict, threshold: float, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Percentile 95% intervals for F1, ROC-AUC, PR-AUC per model and paired full42 - no_ttl39 differences
    (F1, recall, FPR), all from the same row resamples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    groups = {k: score_groups(p) for k, p in probas.items()}
    preds = {k: (p >= threshold).astype(int) for k, p in probas.items()}
    stats = {k: {"f1": [], "roc_auc": [], "pr_auc": [], "recall": [], "fpr": []} for k in probas}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k in probas:
            r = rates(confusion(y, preds[k], w))
            auc, ap = weighted_auc_ap(groups[k][1], len(groups[k][0]), y, w)
            s = stats[k]
            s["f1"].append(r["f1"]); s["recall"].append(r["recall"]); s["fpr"].append(r["fpr"])
            s["roc_auc"].append(auc); s["pr_auc"].append(ap)
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)]
    out = {"models": {k: {m: ci(s[m]) for m in ("f1", "roc_auc", "pr_auc")} for k, s in stats.items()}, "paired_full42_minus_no_ttl39": {}}
    for m in MODELS:
        a, b = f"{m}|full42", f"{m}|no_ttl39"
        if a in stats and b in stats:
            out["paired_full42_minus_no_ttl39"][m] = {
                k: {"point": None, "ci95": ci(np.array(stats[a][k]) - np.array(stats[b][k]))} for k in ("f1", "recall", "fpr")}
    out["n_boot"], out["seed"], out["method"] = n_boot, seed, "row resampling with replacement (weights), percentile 2.5/97.5"
    return out


# ------------------------------------------------------------------------------------------------ data
def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip().replace({"Backdoors": "Backdoor", "": "Normal"})
    return df


def read_once(path: Path, expected_sha256: str, install_guard_after: bool) -> tuple[pd.DataFrame, str]:
    """Open the input exactly once, hash its bytes, (optionally) lock the official file, then parse from memory."""
    with open(path, "rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()
    if install_guard_after:
        lock.install_guard()
    if digest != expected_sha256:
        raise OfficialTestStop(f"input SHA-256 {digest} does not match the expected {expected_sha256}; nothing was parsed")
    df = pd.read_csv(io.BytesIO(data))
    del data
    return df, digest


def check_frame(df: pd.DataFrame, feats: list, train_X: pd.DataFrame, expected_rows: int | None) -> dict:
    missing = [c for c in feats + ["label", "attack_cat"] if c not in df.columns]
    if missing:
        raise OfficialTestStop(f"input lacks columns {missing}")
    if expected_rows is not None and len(df) != expected_rows:
        raise OfficialTestStop(f"input has {len(df)} rows, expected {expected_rows}")
    casts = {}
    for c in feats:
        if df[c].dtype != train_X[c].dtype:
            conv = df[c].astype(train_X[c].dtype)
            if not (conv.astype(df[c].dtype) == df[c]).all():
                raise OfficialTestStop(f"column {c} cannot be represented in the training dtype {train_X[c].dtype}")
            df[c] = conv
            casts[c] = str(train_X[c].dtype)
    cats = {}
    for c in ("proto", "service", "state"):
        known = set(train_X[c].astype(str))
        unseen = df[c].astype(str)[~df[c].astype(str).isin(known)]
        cats[c] = {"rows": int(len(unseen)), "values": sorted(unseen.unique().tolist())}
    return {"rows": int(len(df)), "dtype_casts": casts, "unseen_categories": cats}


# ------------------------------------------------------------------------------------------------ endpoints
def evaluate(df: pd.DataFrame, models: dict, train_hashes: set, threshold: float, n_boot: int = N_BOOT) -> tuple[dict, pd.DataFrame]:
    from src.unsw import v3_data as vd
    feats = vd.feature_order()
    y = df["label"].astype(int).to_numpy()
    h = vd.feature_hash(df)
    seen = np.isin(h, np.fromiter(train_hashes, dtype=h.dtype, count=len(train_hashes)))
    g = pd.DataFrame({"h": h, "y": y})
    conflict = g.groupby("h")["y"].transform("nunique").to_numpy() > 1
    rows = pd.DataFrame({"row": np.arange(len(df)), "label": y, "attack_cat": df["attack_cat"].to_numpy(),
                         "seen_in_training_side": seen, "label_conflict_group": conflict, "feature_hash": h.astype(str)})
    probas, res = {}, {}
    for key, model in models.items():
        p = model.predict_attack_proba(df[feats])
        probas[key] = p
        rows[f"p__{key}"] = p
        rows[f"pred__{key}"] = (p >= threshold).astype(int)
        e = point_endpoints(y, p, threshold)
        pred = (p >= threshold).astype(int)
        cat = {}
        for c in sorted(set(df["attack_cat"]) - {"Normal"}):
            m = (df["attack_cat"].to_numpy() == c) & (y == 1)
            k = int(pred[m].sum())
            cat[c] = {"n": int(m.sum()), "detected": k, "recall": round(k / m.sum(), 6) if m.sum() else None, "wilson95": wilson(k, int(m.sum()))}
        dup = {}
        for name, mask in (("seen", seen), ("unseen", ~seen)):
            c = {k2: int(v) for k2, v in confusion(y[mask], pred[mask]).items()}
            r = rates(c) if mask.any() else {}
            dup[name] = {"rows": int(mask.sum()), **{k2: round(v, 6) for k2, v in r.items()}, "confusion": c,
                         "recall_wilson95": wilson(c["tp"], c["tp"] + c["fn"]), "fpr_wilson95": wilson(c["fp"], c["fp"] + c["tn"])}
        res[key] = {**e, "recall_by_category": cat, "by_duplicate_status": dup}
    boot = bootstrap(y, probas, threshold, n_boot=n_boot)
    for key in res:
        res[key]["bootstrap95"] = boot["models"][key]
    paired = {}
    for m in MODELS:
        a, b = f"{m}|full42", f"{m}|no_ttl39"
        if a in res and b in res:
            paired[m] = {k: {"point": round(res[a][k] - res[b][k], 6), "ci95": boot["paired_full42_minus_no_ttl39"][m][k]["ci95"]}
                         for k in ("f1", "recall", "fpr")}
    summary = {"rows": int(len(df)), "attacks": int(y.sum()), "normals": int((1 - y).sum()),
               "rows_seen_in_training_side": int(seen.sum()), "rows_in_label_conflict_groups": int(conflict.sum()),
               "attack_categories": {k: int(v) for k, v in df["attack_cat"].value_counts().sort_index().items()}}
    return {"data": summary, "models": res, "ttl_comparison_full42_minus_no_ttl39": paired,
            "bootstrap": {k: boot[k] for k in ("n_boot", "seed", "method")}, "threshold": threshold}, rows


# ------------------------------------------------------------------------------------------------ run
def write_json(path: Path, obj) -> str:
    text = json.dumps(obj, indent=1, default=str)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(input_path: Path, expected_sha256: str, out_root: Path, official: bool, expected_rows: int | None,
        n_boot: int = N_BOOT) -> Path:
    if official:
        if lock.is_installed():
            raise OfficialTestStop("the guard is installed in this process; the real run must be started directly")
        sys.addaudithook(_count_official_opens)
        if Path(input_path).resolve() != OFFICIAL_FILE.resolve():
            raise OfficialTestStop("the real run reads only the official test file")
    else:
        if Path(input_path).name.lower() == OFFICIAL_FILE.name.lower():
            raise OfficialTestStop("a stand-in run must not use the official file")
    out_root.mkdir(parents=True, exist_ok=True)
    if official and any(p.is_dir() for p in out_root.iterdir()):
        raise OfficialTestStop(f"{out_root} already holds a run: the official evaluation is single-use")
    run_dir = out_root / datetime.now(timezone.utc).strftime("official_%Y%m%d_%H%M%S" if official else "dryrun_%Y%m%d_%H%M%S")
    run_dir.mkdir()
    t0 = time.perf_counter()
    write_json(run_dir / "ATTEMPT.json", {"started_utc": datetime.now(timezone.utc).isoformat(), "official": official,
                                          "runner_sha256": RUNNER_SHA256, "input_name": Path(input_path).name})
    # everything that does not need the file comes first
    from experiments import unsw_nested_cv as ncv
    from src.unsw import v3_data as vd
    from src.unsw import v3_final_models as fm
    models = {f"{m}|{fs}": fm.load_final_model(m, fs) for m in MODELS for fs in FEATURE_SETS}
    model_hashes = {k: v.sha256 for k, v in models.items()}
    if any(model_hashes[f"{m}|{fs}"] != fm.PINNED_SHA256[(m, fs)] for m in MODELS for fs in FEATURE_SETS):
        raise OfficialTestStop("a model does not match its pinned hash")
    protocol = ncv.load_protocol()
    tr = ncv.load_v3_train(protocol)
    train_hashes = set(vd.feature_hash(tr["X"]).tolist())
    t_ready = time.perf_counter()
    if official and OPEN_COUNT["official"]:
        raise OfficialTestStop("the official file was opened before the single read; stopping")
    # the single read
    df, digest = read_once(Path(input_path), expected_sha256, install_guard_after=official)
    df = clean_categories(df)
    checks = check_frame(df, vd.feature_order(), tr["X"], expected_rows)
    metrics, rows = evaluate(df, models, train_hashes, fm.DECISION_THRESHOLD, n_boot=n_boot)
    rl = run_dir / "rowlevel"
    rl.mkdir()
    pred_path, feat_path = rl / "predictions.csv.gz", rl / "feature_vectors.csv.gz"
    rows.to_csv(pred_path, index=False)
    df[["id"] + vd.feature_order() + ["label", "attack_cat"]].to_csv(feat_path, index=False)
    metrics.update({"input_sha256": digest, "input_checks": checks, "official": official,
                    "statement": "Single predeclared evaluation; no model, threshold or analysis was changed after the file was read."
                    if official else "Stand-in dry run; numbers are meaningless."})
    mh = write_json(run_dir / "metrics.json", metrics)
    manifest = {"protocol": "docs/validation_protocols_v1.md P1 (approved Nov 20, 2026)", "runner_sha256": RUNNER_SHA256,
                "input": {"name": Path(input_path).name, "sha256": digest, "rows": checks["rows"],
                          "open_attempts_counted": OPEN_COUNT["official"] if official else None},
                "models": model_hashes, "metrics_sha256": mh,
                "rowlevel_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (pred_path, feat_path)},
                "rowlevel_committed": False, "guard_installed_after_read": bool(official),
                "seconds": {"preparation": round(t_ready - t0, 1), "total": round(time.perf_counter() - t0, 1)},
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
    write_json(run_dir / "manifest.json", manifest)
    (run_dir / "ATTEMPT.json").rename(run_dir / "ATTEMPT_COMPLETED.json")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--official", action="store_true")
    g.add_argument("--stand-in")
    ap.add_argument("--stand-in-sha256")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.official:
        if a.n_boot != N_BOOT:
            raise OfficialTestStop("the real run uses the predeclared number of bootstrap resamples")
        d = run(OFFICIAL_FILE, EXPECTED_SHA256, OUT_ROOT, official=True, expected_rows=EXPECTED_ROWS)
    else:
        d = run(Path(a.stand_in), a.stand_in_sha256, DRYRUN_ROOT, official=False, expected_rows=None, n_boot=a.n_boot)
    print(json.dumps({"run": str(d)}))


if __name__ == "__main__":
    main()
