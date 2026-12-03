"""Independent audit of a P2 run (selection rules, model configurations, metrics and bootstrap).

    python experiments/run_guarded.py experiments/unsw_p2_chrono_audit.py <run dir> [--selection-only]

Re-derives with its own code: the Feb 18 period, the label-conflict exclusion, the time cut, the eligible blocks
after cross-cut de-duplication, the largest-remainder category allocation, the T sample (same seed recipe) and the
R matching constraints; checks duplicate isolation, sizes and label counts. With the fit outputs, recomputes every
endpoint with scikit-learn from the stored per-row predictions, re-runs the bootstrap with scikit-learn metrics, and
checks that every refitted configuration equals the pinned model's hyperparameters. Writes audit*.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import unsw_p2_chrono as p2  # noqa: E402  (loader and constants only)
from src.unsw import v3_data as vd  # noqa: E402

run = Path(sys.argv[1])
selection_only = "--selection-only" in sys.argv
H = lambda b: hashlib.sha256(b).hexdigest()
mtext = (run / "build_manifest.json").read_text(encoding="utf-8")
man = json.loads(mtext)
out = {"build_manifest_hash_ok": H(mtext.encode()) == (run / "build_manifest.sha256").read_text().strip()}
stext = (run / "selection.json").read_text(encoding="utf-8")
out["selection_hash_ok"] = H(stext.encode()) == man["selection_sha256"]
sets = {k: np.array(v, dtype=np.int64) for k, v in json.loads(stext)["sets"].items()}
feats = vd.feature_order()
part = vd.load_official_train()
raw = p2.load_raw(part[feats].dtypes, feats)
out["raw_hashes_ok"] = {p.name: p2.sha256_file(p) for p in p2.RAW_FILES + [p2.FEATURES_FILE]} == man["raw_sha256"]
out["mapping_check_passed_in_manifest"] = man["mapping_check"]["passed"]

# own re-derivation
t = np.sort(raw["Stime"].unique()); g = np.diff(t); j = int(np.argmax(g))
feb = raw[raw["Stime"] > t[j]].copy()
feb["key"] = pd.util.hash_pandas_object(feb[feats], index=False).to_numpy()
nlab = feb.groupby("key")["label"].nunique()
conf_keys = set(nlab[nlab > 1].index)
ok = feb[~feb["key"].isin(conf_keys)]
t_c = ok["Stime"].min() + 0.8 * (ok["Ltime"].max() - ok["Stime"].min())
E = ok[ok["Stime"] < t_c]
L = ok[(ok["Stime"] >= t_c) & ~ok["key"].isin(set(E["key"]))]
F = feb.set_index("rid")
c = {}
c["t_c_equal"] = abs(t_c - man["t_c"]) < 1e-9
c["feb18_count_equal"] = len(feb) == man["feb18_records"]
c["conflict_rows_equal"] = int(feb["key"].isin(conf_keys).sum()) == man["label_conflict_rows_removed"]
c["cross_cut_removed_equal"] = int(((ok["Stime"] >= t_c) & ok["key"].isin(set(E["key"]))).sum()) == man["cross_cut_duplicates_removed_from_L"]
c["all_selected_in_feb18"] = all(np.isin(v, F.index.to_numpy()).all() for v in sets.values())
c["no_selected_in_conflict_groups"] = not any(F.loc[v, "key"].isin(conf_keys).any() for v in sets.values())
c["T_train_before_cut"] = bool((F.loc[sets["T_train"], "Stime"] < t_c).all())
c["T_test_after_cut"] = bool((F.loc[sets["T_test"], "Stime"] >= t_c).all())
c["T_train_in_E"] = bool(np.isin(sets["T_train"], E["rid"]).all())
c["T_test_in_L"] = bool(np.isin(sets["T_test"], L["rid"]).all())
tgt = man["feasibility"].get("targets_after", man["feasibility"]["targets"])
for name, b in (("T_train", "E"), ("T_test", "L")):
    d = F.loc[sets[name]]
    c[f"{name}_label_counts"] = [int((d["label"] == 0).sum()), int((d["label"] == 1).sum())] == tgt[b]
    blk = E if b == "E" else L
    cnt = blk[blk["label"] == 1]["attack_cat"].value_counts().to_dict()
    n = tgt[b][1]; tot = sum(cnt.values())
    ex = {k: n * v / tot for k, v in cnt.items()}; fl = {k: int(np.floor(x)) for k, x in ex.items()}
    for k in sorted(cnt, key=lambda k: (-(ex[k] - fl[k]), k))[: n - sum(fl.values())]:
        fl[k] += 1
    got = d[d["label"] == 1]["attack_cat"].value_counts().to_dict()
    c[f"{name}_category_allocation"] = {k: v for k, v in fl.items() if v} == got
for a, b in (("T_train", "T_test"), ("R_train", "R_test")):
    c[f"{a}_{b}_ids_disjoint"] = not set(sets[a]) & set(sets[b])
    c[f"{a}_{b}_vectors_disjoint"] = not set(F.loc[sets[a], "key"]) & set(F.loc[sets[b], "key"])
for s in ("R_train", "R_test"):
    c[f"{s}_within_T_pool"] = bool(np.isin(sets[s], np.concatenate([sets["T_train"], sets["T_test"]])).all())
lab = lambda s: [int((F.loc[sets[s], "label"] == v).sum()) for v in (0, 1)]
c["R_train_matches_T_train_size_and_labels"] = lab("R_train") == lab("T_train")
sf = man["R"]["test_shortfall_by_label"]
c["R_test_matches_T_test_labels_minus_shortfall"] = lab("R_test") == [lab("T_test")[0] - int(sf["0"]), lab("T_test")[1] - int(sf["1"])]
# own T-sample re-draw with the documented recipe
rng = np.random.default_rng(p2.SEED_T)
redraw = {}
for name, blk, b in (("T_train", E, "E"), ("T_test", L, "L")):
    ids = list(rng.choice(np.sort(blk.loc[blk["label"] == 0, "rid"].to_numpy()), size=tgt[b][0], replace=False))
    att = blk[blk["label"] == 1]
    alloc = man["allocation"][b]
    for k in sorted(alloc):
        if alloc[k]:
            ids += list(rng.choice(np.sort(att.loc[att["attack_cat"] == k, "rid"].to_numpy()), size=alloc[k], replace=False))
    redraw[name] = sorted(int(i) for i in ids)
c["T_sample_reproduced"] = redraw["T_train"] == sets["T_train"].tolist() and redraw["T_test"] == sets["T_test"].tolist()
pool = pd.concat([F.loc[sets["T_train"]], F.loc[sets["T_test"]]])
rr = p2.r_select(pool, F.loc[sets["T_train"], "label"].to_numpy(), F.loc[sets["T_test"], "label"].to_numpy())
c["R_selection_reproduced"] = rr[0] == sets["R_train"].tolist() and rr[1] == sets["R_test"].tolist()
out["selection_checks"] = c
out["selection_all_pass"] = all(c.values()) and out["build_manifest_hash_ok"] and out["selection_hash_ok"] and out["raw_hashes_ok"]
if selection_only:
    (run / "audit_selection.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    raise SystemExit(0)

# fit outputs
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
fman = json.loads((run / "fit_manifest.json").read_text(encoding="utf-8"))
mtxt = (run / "metrics.json").read_text(encoding="utf-8")
M = json.loads(mtxt)
out["metrics_hash_ok"] = H(mtxt.encode()) == fman["metrics_sha256"]
out["rowlevel_hashes_ok"] = all(p2.sha256_file(run / "rowlevel" / n) == h for n, h in fman["rowlevel_sha256"].items())
cfg = {}
for m in p2.MODELS:
    for fs in p2.FEATURE_SETS:
        pin = fm.load_final_model(m, fs)
        cfg[f"{m}|{fs}"] = H(json.dumps(pin.pipeline.get_params(deep=True), sort_keys=True, default=str).encode()) == fman["configs"][f"{m}|{fs}"]["params_sha256"]
out["configs_equal_pinned"] = cfg
z = norm.ppf(0.975)
wil = lambda k, n: [max(0.0, (k / n + z * z / (2 * n)) / (1 + z * z / n) - z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)),
                    min(1.0, (k / n + z * z / (2 * n)) / (1 + z * z / n) + z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n))] if n else [None, None]
close = lambda a, b, tol=2e-6: all(close(x, y, tol) for x, y in zip(a, b)) if isinstance(a, list) else (a is None and b is None) or abs(a - b) <= tol
R = {cnd: pd.read_csv(run / "rowlevel" / f"predictions_{cnd}.csv.gz") for cnd in ("T", "R")}
c["rowlevel_ids_match_selection"] = R["T"]["rid"].tolist() == sets["T_test"].tolist() and R["R"]["rid"].tolist() == sets["R_test"].tolist()
mism = []
for cnd in ("T", "R"):
    y = R[cnd]["label"].to_numpy()
    for k in [x[3:] for x in R[cnd].columns if x.startswith("p__")]:
        p = R[cnd][f"p__{k}"].to_numpy(); pr = (p >= 0.5).astype(int); v = M["conditions"][cnd][k]
        tp = int(((y == 1) & (pr == 1)).sum()); fp = int(((y == 0) & (pr == 1)).sum()); fn = int(((y == 1) & (pr == 0)).sum()); tn = int(((y == 0) & (pr == 0)).sum())
        own = {"f1": f1_score(y, pr), "recall": tp / (tp + fn), "fpr": fp / (fp + tn), "precision": tp / (tp + fp), "accuracy": (tp + tn) / len(y),
               "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
        mism += [f"{cnd}:{k}:{n}" for n, x in own.items() if not close(x, v[n], 1e-6)]
        if v["confusion"] != {"tp": tp, "fp": fp, "fn": fn, "tn": tn}:
            mism.append(f"{cnd}:{k}:confusion")
        for n, (a, b) in {"recall_wilson95": (tp, tp + fn), "fpr_wilson95": (fp, fp + tn), "precision_wilson95": (tp, tp + fp)}.items():
            if not close(wil(a, b), v[n]):
                mism.append(f"{cnd}:{k}:{n}")
        for cat, d in v["recall_by_category"].items():
            msk = (R[cnd]["attack_cat"].to_numpy() == cat) & (y == 1)
            if d["detected"] != int(pr[msk].sum()) or d["n"] != int(msk.sum()):
                mism.append(f"{cnd}:{k}:cat:{cat}")
out["point_mismatches"] = mism
rng = np.random.default_rng(M["bootstrap"]["seed"])
keys = [x[3:] for x in R["T"].columns if x.startswith("p__")]
st = {cnd: {k: {m: [] for m in ("f1", "recall", "fpr", "roc_auc", "pr_auc")} for k in keys} for cnd in ("T", "R")}
for _ in range(M["bootstrap"]["n_boot"]):
    for cnd in ("T", "R"):
        y = R[cnd]["label"].to_numpy(); n = len(y)
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k in keys:
            p = R[cnd][f"p__{k}"].to_numpy(); pr = (p >= 0.5).astype(int)
            tp = np.sum(w * (y == 1) * pr); fn = np.sum(w * (y == 1) * (1 - pr)); fp = np.sum(w * (y == 0) * pr); tn = np.sum(w * (y == 0) * (1 - pr))
            s = st[cnd][k]
            s["f1"].append(f1_score(y, pr, sample_weight=w)); s["recall"].append(tp / (tp + fn)); s["fpr"].append(fp / (fp + tn))
            s["roc_auc"].append(roc_auc_score(y, p, sample_weight=w)); s["pr_auc"].append(average_precision_score(y, p, sample_weight=w))
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
bm = []
for cnd in ("T", "R"):
    for k in keys:
        for m in ("f1", "roc_auc", "pr_auc"):
            if not close(ci(st[cnd][k][m]), M["conditions"][cnd][k]["bootstrap95"][m]):
                bm.append(f"{cnd}:{k}:{m}")
for k in keys:
    for m in ("f1", "recall", "fpr"):
        if not close(ci(np.array(st["T"][k][m]) - np.array(st["R"][k][m])), M["t_minus_r"][k][m]["ci95"]):
            bm.append(f"diff:{k}:{m}")
out["bootstrap_mismatches"] = bm
out["all_checks_pass"] = (out["selection_all_pass"] and all(c.values()) and out["metrics_hash_ok"] and out["rowlevel_hashes_ok"]
                          and all(cfg.values()) and not mism and not bm)
(run / "audit.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
