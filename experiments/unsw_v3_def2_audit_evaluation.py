"""Independent audit of the DEF-2 evaluation (read-only for all run files). Re-screens every evaluated row with the frozen
explainers, recomputes T, flags, intervals and the flow-level endpoint with its own code, and compares with evaluation.json.
Writes evaluation_audit.json and evaluation_audit_scores.csv.gz into the run folder (new files only)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

root, run = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from experiments import unsw_v3_def2 as d2  # noqa: E402
from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import v3_data as vd, v3_explain as vx, v3_final_models as fm  # noqa: E402

H = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
EXPECT = {"parts": "bf3c5aa119685a6e8b4b16868404f30ce1017dcc65166384d3a16eb26ef02d3f",
          "thresholds": "5e40bd7381f0e51e67369d40530fd17456fc9f5dff18dd34a08192c79982d11c"}
out = {"hashes": {}}
for f in ("parts", "thresholds"):
    h = H(run / f"{f}.json")
    out["hashes"][f] = {"sha256": h, "matches_stored": h == (run / f"{f}.sha256").read_text().strip(), "matches_approved": h == EXPECT[f]}
E = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
F = json.loads((run / "thresholds.json").read_text(encoding="utf-8"))
P = json.loads((run / "parts.json").read_text(encoding="utf-8"))
runner = H(root / "experiments" / "unsw_v3_def2.py")
out["evaluation_sha256"] = H(run / "evaluation.json")
out["runner_consistent"] = E["runner_sha256"] == F["runner_sha256"] == P["runner_sha256"] == runner
out["evaluation_cites_thresholds"] = E["thresholds_sha256"] == EXPECT["thresholds"]
out["official_test_used"] = E["official_test_used"]


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def cp(k, n):
    return [round(0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 5), round(1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)), 5)]


protocol, v3, df, split, sample = d2.load_context()
train_X = ncv.load_v3_train(protocol)["X"]
X = df.set_index("id")
feats = vd.feature_order()
originals = [int(i) for i in pd.read_csv(root / "results" / "v3_prep" / "g1_subsample" / "subsample.csv")["id"]]
# own rebuild of the G4 RF D8 candidates
h = pd.read_csv(d2.G4_PRIMARY / "heldout_random_forest_full42.csv.gz", float_precision="round_trip")
d8 = h["d8_diagnostic"].astype(str).str.lower().eq("true")
h = h[d8].copy()
h["d14"] = h["confirmed_d8_diagnostic"].astype(str).str.lower().eq("true")
cand = {}
for r in h.itertuples():
    x = X.loc[int(r.sample_position), feats].copy()
    for f, v in json.loads(r.changes_json).items():
        x[f] = v
    cand[r.candidate_uid] = x
cand_X = pd.DataFrame(cand).T[feats].infer_objects()
out["candidates"] = {"d8": int(len(h)), "d14_confirmed": int(h["d14"].sum()), "d8_only": int((~h["d14"]).sum()),
                     "flows_with_d14": int(h.loc[h["d14"], "sample_position"].nunique()),
                     "flows_with_any_d8": int(h["sample_position"].nunique())}
excluded = {k: set(v["ids"]) for k, v in P["meta"]["unencodable_excluded"].items()}
rows, res = [], {}
for m in d2.MODELS:
    r = F["models"][m]
    cols, tau = r["columns"], r["thresholds"]["deployed_tau"]
    fit = {c: np.sort(np.asarray(r["transform"]["fit_sorted"][c], float)) for c in cols}

    def T(d):
        u = np.column_stack([np.array([np.count_nonzero(fit[c] <= s) / len(fit[c]) + max(0.0, s - fit[c][-1]) for s in d[c]]) for c in cols])
        return u.max(axis=1), np.array(cols)[u.argmax(axis=1)]
    model, lime, codec, tex, kind = d2.explainers(m, train_X)
    sets = {"V_A": X.loc[P["parts"][f"{m}|A"]["v"]["ids"], feats], "V_N": X.loc[P["parts"][f"{m}|N"]["v"]["ids"], feats],
            "original_27": X.loc[originals, feats]}
    if m == "random_forest":
        sets["g4_candidates"] = cand_X
    mr = {"deployed_tau": tau, "checks": {}}
    t0 = time.perf_counter(); n = 0
    for name, S in sets.items():
        sc = d2.screen(m, model, lime, codec, tex, kind, S)
        n += len(sc)
        t, arg = T(sc)
        flag = t > tau
        df_ = sc.assign(T=t, argmax=arg, flag=flag, set=name, model=m)
        rows.append(df_.reset_index().rename(columns={"key": "row_key"}))
        mr[name] = {"n": int(len(sc)), "flagged": int(flag.sum()), "max_shap_gap": (float(sc["shap_gap"].max()) if "shap_gap" in sc else None),
                    "trigger_counts": pd.Series(arg[flag]).value_counts().to_dict()}
        if name in ("V_A", "V_N"):
            k = int(flag.sum())
            mr[name].update({"rate": round(k / len(sc), 5), "wilson95": wilson(k, len(sc)), "clopper_pearson95": cp(k, len(sc))})
            mr["checks"][f"{name}_matches_evaluation"] = (E["results"][m][name]["flagged"] == k and E["results"][m][name]["n"] == len(sc)
                                                         and E["results"][m][name]["wilson95"] == wilson(k, len(sc))
                                                         and E["results"][m][name]["clopper_pearson95"] == cp(k, len(sc)))
            mr["checks"][f"{name}_no_excluded_ids"] = not (set(S.index) & excluded[f"{m}|{name[-1]}"])
            if name == "V_A":
                cats = X.loc[S.index, "attack_cat"]
                mr[name]["flagged_by_category"] = cats[flag].value_counts().to_dict()
        if name == "original_27":
            mr["checks"]["originals_match_evaluation"] = E["results"][m]["original_27_flows"]["flagged"] == int(flag.sum())
            mr[name]["flagged_ids"] = [int(i) for i in S.index[flag]]
        if name == "g4_candidates":
            f = pd.Series(flag, index=sc.index)
            for s, mask in (("g4_rf_d14_confirmed", h["d14"]), ("g4_rf_d8_only", ~h["d14"])):
                part = h[mask.to_numpy()]
                ff = f.loc[part["candidate_uid"]]
                k = int(ff.sum())
                mr[s] = {"candidates": int(len(part)), "flagged": k, "wilson95": wilson(k, len(part)), "clopper_pearson95": cp(k, len(part)),
                         "flows": int(part["sample_position"].nunique())}
                by_flow = part.assign(flag=ff.to_numpy()).groupby("sample_position")["flag"].agg(["all", "sum", "count"])
                mr[s]["per_flow"] = {int(k_): [int(v["sum"]), int(v["count"])] for k_, v in by_flow.iterrows()}
                e = E["results"][m][s]
                mr["checks"][f"{s}_matches_evaluation"] = e["flagged"] == k and e["candidates"] == len(part) and e["wilson95"] == wilson(k, len(part))
                if s == "g4_rf_d14_confirmed":
                    k_res = int((~by_flow["all"]).sum())
                    mr[s].update({"flows_with_an_unflagged_confirmed_candidate": k_res, "flows_fully_intercepted": int(by_flow["all"].sum()),
                                  "residual_rate_of_27": round(k_res / 27, 5), "residual_wilson95": wilson(k_res, 27), "residual_cp95": cp(k_res, 27)})
                    mr["checks"]["flow_level_matches_evaluation"] = (e["flows_with_an_unflagged_confirmed_candidate"] == k_res
                                                                     and e["residual_wilson95"] == wilson(k_res, 27) and e["flows_with_confirmed"] == len(by_flow))
    sec = time.perf_counter() - t0
    mr["audit_timing"] = {"screenings": n, "seconds": round(sec, 1), "seconds_per_screening": round(sec / n, 3)}
    mr["checks"]["screenings_match_evaluation"] = E["timing"][m]["screenings"] == n
    res[m] = mr
out["models"] = res
out["thresholds_unchanged_after_evaluation"] = H(run / "thresholds.json") == EXPECT["thresholds"]
out["all_checks_pass"] = (all(v["matches_stored"] and v["matches_approved"] for v in out["hashes"].values()) and out["runner_consistent"]
                          and out["evaluation_cites_thresholds"] and not out["official_test_used"] and out["thresholds_unchanged_after_evaluation"]
                          and all(all(m["checks"].values()) for m in res.values()))
pd.concat(rows, ignore_index=True).to_csv(run / "evaluation_audit_scores.csv.gz", index=False)
(run / "evaluation_audit.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1, default=str))
