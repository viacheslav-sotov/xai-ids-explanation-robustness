"""Independent read-only audit of DEF-2 calibration output (amendment DEF2-A1). Recomputes the transform, the PAC order
statistics and the thresholds with its own code, checks hashes and checkpoint identities, and re-scores a few rows."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

root, run = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from experiments import unsw_v3_def2 as d2  # noqa: E402
from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import v3_data as vd, v3_explain as vx, v3_final_models as fm  # noqa: E402

H = lambda b: hashlib.sha256(b).hexdigest()
out = {}
tb = (run / "thresholds.json").read_bytes()
out["thresholds_sha_match"] = H(tb) == (run / "thresholds.sha256").read_text().strip()
out["thresholds_sha256"] = H(tb)
F = json.loads(tb)
P = json.loads((run / "parts.json").read_bytes())
out["parts_sha_match"] = F["parts_sha256"] == (run / "parts.sha256").read_text().strip() == H((run / "parts.json").read_bytes())
runner = H((root / "experiments" / "unsw_v3_def2.py").read_bytes())
out["runner_consistent"] = F["runner_sha256"] == P["runner_sha256"] == runner
out["alpha_delta_rule"] = [F["alpha"], F["delta_per_stratum"], F["rule"]]
out["resumed_from_checkpoint"] = F["resumed_from_checkpoint"]
out["preflight_sets"] = len(F["preflight_encodable_sets"])


def pac_k(n, a=0.05, d=0.025):
    ks = [k for k in range(1, n + 1) if binom.sf(k - 1, n, 1 - a) <= d]
    return ks[0] if ks else None


protocol, v3, df, split, sample = d2.load_context()
train_X = ncv.load_v3_train(protocol)["X"]
Xall = df.set_index("id")[vd.feature_order()]
models = {}
for m, r in F["models"].items():
    mo = fm.load_final_model(m, "full42")
    keys = [f"{m}|{g}" for g in ("A", "N")]
    fit_ids = sum((P["parts"][k]["c_fit"]["ids"] for k in keys), [])
    cal_ids = {k.split("|")[1]: P["parts"][k]["c_cal"]["ids"] for k in keys}
    cj = run / d2.CKPT_DIR / f"{m}.json"
    ck = json.loads(cj.read_bytes())
    c = {"checkpoint_sha_match": H(cj.read_bytes()) == (run / d2.CKPT_DIR / f"{m}.sha256").read_text().strip() == F["checkpoint_sha256"][m],
         "checkpoint_identity": ck["identity"]["model_sha256"] == mo.sha256 and ck["identity"]["parts_sha256"] == F["parts_sha256"]
         and ck["identity"]["runner_sha256"] == runner and ck["identity"]["fit_ids"] == fit_ids and ck["identity"]["cal_ids"] == cal_ids
         and ck["identity"]["lime_settings_sha256"] == vx.settings_hash(vx.lime_settings(len(mo.features)))
         and ck["identity"]["screen_seeds"] == [501, 502, 503, 504],
         "checkpoint_scores_equal_thresholds_json": ck["fit_scores"] == r["fit_scores"] and ck["cal_scores"] == r["cal_scores"]}
    fit = pd.DataFrame(r["fit_scores"]).set_index("key")
    cal = {g: pd.DataFrame(v).set_index("key") for g, v in r["cal_scores"].items()}
    cols = ["S1a", "S1b", "S2a", "S2b"] if m in ("random_forest", "xgboost") else ["S1a", "S1b"]
    c["columns_ok"] = r["columns"] == cols
    c["fit_ids_ok"] = list(fit.index) == fit_ids and len(fit) == 200
    c["cal_ids_ok"] = all(list(cal[g].index) == cal_ids[g] and len(cal[g]) == 199 for g in cal)
    c["scores_in_unit_range"] = bool(all(((d[cols] >= 0) & (d[cols] <= 1)).all().all() for d in [fit, *cal.values()]))
    # own transform
    srt = {col: np.sort(fit[col].to_numpy(float)) for col in cols}

    def T(d):
        u = [np.array([np.sum(srt[col] <= s) / len(srt[col]) + max(0.0, s - srt[col][-1]) for s in d[col].to_numpy(float)]) for col in cols]
        return np.max(np.column_stack(u), axis=1)
    th = {}
    for g, d in cal.items():
        t = np.sort(T(d)); k = pac_k(len(t))
        th[g] = {"n": len(t), "k": k, "tau": float(t[k - 1])}
    dep = max(th["A"]["tau"], th["N"]["tau"])
    c["k_196"] = all(th[g]["k"] == 196 == r["thresholds"][g]["k"] for g in th)
    c["tau_recomputed_equal"] = all(th[g]["tau"] == r["thresholds"][g]["tau"] and th[g]["n"] == r["thresholds"][g]["n"] for g in th)
    c["deployed_is_max"] = dep == r["thresholds"]["deployed_tau"]
    degen = [col for col in cols if srt[col][0] == srt[col][-1]]
    c["degenerate_recomputed_equal"] = degen == r["transform"]["degenerate"]
    c["fit_sorted_equal"] = all(srt[col].tolist() == r["transform"]["fit_sorted"][col] for col in cols)
    gaps = [x for d in [fit, *cal.values()] for x in (d["shap_gap"].tolist() if "shap_gap" in d else [])]
    c["shap_unreliable_rows_zero"] = r["shap_unreliable_rows"] == 0 and all(g <= vx.ADDITIVITY_TOL for g in gaps)
    # spot re-score: first 2 calibration rows of each group, bit-identical
    model, lime, codec, tex, kind = d2.explainers(m, train_X)
    re = []
    for g in ("A", "N"):
        ids = cal_ids[g][:2]
        sc = d2.screen(m, model, lime, codec, tex, kind, Xall.loc[ids])
        re += [bool(sc.loc[i, cols].to_numpy(float).tolist() == cal[g].loc[i, cols].to_numpy(float).tolist()) for i in ids]
    c["spot_rescore_identical"] = all(re) and len(re) == 4
    models[m] = {"checks": c, "thresholds": r["thresholds"], "degenerate": degen,
                 "max_shap_gap": (max(gaps) if gaps else None),
                 "cal_rows_above_tau": {g: int((T(d) > dep).sum()) for g, d in cal.items()},
                 "cal_rows_above_own_tau": {g: int((T(d) > th[g]["tau"]).sum()) for g, d in cal.items()},
                 "score_means": {g: {col: round(float(d[col].mean()), 4) for col in cols} for g, d in {"fit": fit, **cal}.items()},
                 "timing": F["timing"][m]}
out["models"] = models
out["all_checks_pass"] = (out["thresholds_sha_match"] and out["parts_sha_match"] and out["runner_consistent"]
                          and all(all(v["checks"].values()) for v in models.values()))
print(json.dumps(out, indent=1, default=str))
