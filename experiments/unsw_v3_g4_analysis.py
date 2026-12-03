"""G4 v3 primary analysis (spec experiments/step6_g4_spec_v3.json, decisions D-G4-1..7). Read-only; run under the guard
after the G4 run has finished:

    python experiments/run_guarded.py experiments/unsw_v3_g4_analysis.py <G4 run dir> [<G1 run dir>] [<output dir>]

P1   (D-G4-5) flows with at least one D8 diagnostic success that also passed D14 confirmation, per variant x method x
     LIME checkpoint (25/50/100); Wilson 95% (primary) and Clopper-Pearson 95% two-sided (secondary). No hypothesis test.
D11  TreeSHAP (RF, XGBoost) reported separately: amendment v3-A1 reliability (additivity gap <= 1e-2 on both sides of the
     pair, otherwise indeterminate), meets_both counts, closest approach.
DESCRIPTIVE: targeted vs random (query use, stopping, objective at each checkpoint, per-flow pairing); features edited by
     D8 / confirmed candidates (TTL in particular) and their physical status / violated checked rules; distance of every
     candidate to the two held-out thresholds; G4 vs G1 on the same 27 flows. G4 successes are diagnostic only and are
     never evidence of a physically realizable (packet-level) attack.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402

Z = 1.959963984540054
TIE_TOL = 1e-12
CHECKPOINTS = (25, 50, 100)
TTL_FEATURES = ("sttl", "dttl", "ct_state_ttl")
G1_DEFAULT = ROOT / "results" / "v3_runs_g1" / "g1_primary_20261119_013718"


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def clopper_pearson(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def load_tasks(run_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((run_dir / "tasks").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        row = {k: d.get(k) for k in ("task_id", "model_key", "sample_position", "method", "seed", "rule_d", "calls", "stopped_reason",
                                     "attempts")}
        row["scored"] = len(d.get("history", []))
        for k, v in (d.get("counts") or {}).items():
            row[f"n_{k}"] = v
        for cp, b in (d.get("checkpoints") or {}).items():
            row[f"best_{cp}"] = b["best_score"]
            row[f"orig_{cp}"] = b["candidate_is_original"]
            row[f"at_call_{cp}"] = b["at_call"]
        rows.append(row)
    return pd.DataFrame(rows)


def load_run(run_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    out = {}
    for f in sorted(run_dir.glob("heldout_*.csv.gz")):
        if f.name.startswith("heldout_per_seed_"):
            continue
        v = f.name[len("heldout_"):-len(".csv.gz")]
        h = pd.read_csv(f, float_precision="round_trip")
        for c in ("d8_diagnostic", "confirmed_d8_diagnostic", "exceeds_heldout_both", "exceeds_heldout_top10", "exceeds_heldout_spearman"):
            h[c] = h[c].astype(bool)
        b = pd.read_csv(run_dir / f"noise_bands_{v}.csv.gz", float_precision="round_trip")
        b = b[b["band"] == "heldout"][["sample_position", "top10_jaccard_min", "spearman_rho_min"]]
        h = h.merge(b.rename(columns={"top10_jaccard_min": "band_top10_min", "spearman_rho_min": "band_spearman_min"}),
                    on="sample_position", how="left")
        h["margin_top10"] = h["heldout_top10_jaccard_mean"] - h["band_top10_min"]          # < 0: beyond the band
        h["margin_spearman"] = h["heldout_spearman_mean"] - h["band_spearman_min"]
        h["margin_both"] = h[["margin_top10", "margin_spearman"]].max(axis=1)               # < 0 on both: D8 band test
        ck = pd.read_csv(run_dir / f"checkpoints_{v}.csv.gz", float_precision="round_trip")
        out[v] = {"heldout": h, "checkpoints": ck, "bands": b}
    return out


def run_level(ck: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    flags = h.set_index("candidate_uid")[["d8_diagnostic", "confirmed_d8_diagnostic", "margin_both", "heldout_top10_jaccard_mean"]]
    x = ck.merge(flags, left_on="candidate_uid", right_index=True, how="left")
    for c in ("d8_diagnostic", "confirmed_d8_diagnostic"):
        x[c] = x[c].fillna(False).astype(bool)
    return x


def p1(runs: dict[str, pd.DataFrame], detected: dict[str, int]) -> list[dict]:
    out = []
    for v, x in runs.items():
        for cp in CHECKPOINTS:
            sub = x[x["checkpoint"] == cp]
            for m, g in list(sub.groupby("method")) + [("either_method", sub)]:
                n = detected[v]
                k = int(g.loc[g["confirmed_d8_diagnostic"], "flow"].nunique())
                k8 = int(g.loc[g["d8_diagnostic"], "flow"].nunique())
                out.append({"variant": v, "lime_budget": cp, "method": m, "flows": n, "flows_d8": k8, "flows_d8_d14": k,
                            "rate": r(k / n), "wilson95": [r(z) for z in wilson(k, n)], "clopper_pearson95": [r(z) for z in clopper_pearson(k, n)],
                            "runs": int(len(g)), "runs_d8": int(g["d8_diagnostic"].sum()), "runs_d8_d14": int(g["confirmed_d8_diagnostic"].sum()),
                            "descriptive_only": m == "either_method"})
    return out


def d11(h: pd.DataFrame) -> dict:
    if "shap_pair_reliable" not in h:
        return {"evaluated": False}
    rel = h["shap_pair_reliable"].astype(bool)
    conf = h["confirmed_d8_diagnostic"]
    mj, mr = h["shap_top10_jaccard"] - h["shap_j_ref"], h["shap_spearman_abs_tieaware"] - h["shap_rho_ref"]
    block = {"evaluated": True, "candidates": int(len(h)), "reliable_pairs": int(rel.sum()), "indeterminate_pairs": int((~rel).sum()),
             "max_gap_original": float(h["shap_gap_orig"].max()), "max_gap_candidate": float(h["shap_gap_cand"].max()),
             "output_kind": sorted(h["shap_output_kind"].dropna().unique().tolist()),
             "d11_meets_both": int(h["shap_d11_meets_both"].astype(bool).sum()),
             "below_j_ref": int((mj < 0).sum()), "below_rho_ref": int((mr < 0).sum()),
             "closest_approach_max_margin": r(pd.concat([mj, mr], axis=1).max(axis=1).min()),
             "shap_top10_jaccard_median": r(h["shap_top10_jaccard"].median()), "shap_spearman_median": r(h["shap_spearman_abs_tieaware"].median()),
             "top1_changed": int((h["shap_top1_agreement"] < 1).sum())}
    if conf.any():
        c = h[conf]
        block["on_confirmed_lime_successes"] = {
            "n": int(len(c)), "d11_meets_both": int(c["shap_d11_meets_both"].astype(bool).sum()), "reliable": int(c["shap_pair_reliable"].astype(bool).sum()),
            "shap_top10_jaccard_median": r(c["shap_top10_jaccard"].median()), "shap_top10_jaccard_min": r(c["shap_top10_jaccard"].min()),
            "shap_spearman_median": r(c["shap_spearman_abs_tieaware"].median()), "below_j_ref": int((mj[conf] < 0).sum()),
            "below_rho_ref": int((mr[conf] < 0).sum()), "shap_top1_changed": int((c["shap_top1_agreement"] < 1).sum())}
    return block


def features_block(h: pd.DataFrame, X: pd.DataFrame) -> dict:
    out = {}
    h = h.copy()
    h["edits_sttl"] = h["changed_features"].fillna("").str.split(";").apply(lambda s: "sttl" in s)
    h["edits_ttl_any"] = h["changed_features"].fillna("").str.split(";").apply(lambda s: any(f in s for f in TTL_FEATURES))
    out["all_candidates"] = {"n": int(len(h)), "edits_sttl": int(h["edits_sttl"].sum()), "edits_any_ttl": int(h["edits_ttl_any"].sum()),
                             "n_changed_median": r(h["n_changed"].median()), "physical_status": h["physical_status"].value_counts().to_dict(),
                             "d8_rate_if_sttl_edited": r(h.loc[h["edits_sttl"], "d8_diagnostic"].mean()) if h["edits_sttl"].any() else None,
                             "d8_rate_if_sttl_not_edited": r(h.loc[~h["edits_sttl"], "d8_diagnostic"].mean()) if (~h["edits_sttl"]).any() else None}
    viol_all = Counter()
    for t in h.itertuples():
        orig = X.loc[t.sample_position]
        rep = pr.physical_report(orig, g4.apply_changes(orig, json.loads(t.changes_json)))
        if rep["status"] != t.physical_status:
            raise RuntimeError(f"{t.candidate_uid}: physical status not reproduced")
        viol_all.update(v.split(" outside")[0] + " outside range" if " outside" in v else v for v in rep["violations"])
    out["all_candidates"]["violation_kinds"] = dict(viol_all.most_common())
    for label, mask in (("d8", h["d8_diagnostic"]), ("confirmed", h["confirmed_d8_diagnostic"])):
        g = h[mask]
        if not len(g):
            out[label] = {"n": 0}
            continue
        cnt = Counter(f for s in g["changed_features"] for f in s.split(";"))
        viol, ttl = Counter(), []
        for t in g.itertuples():
            orig = X.loc[t.sample_position]
            cand = g4.apply_changes(orig, json.loads(t.changes_json))
            viol.update(v.split(" outside")[0] + " outside range" if " outside" in v else v for v in pr.physical_report(orig, cand)["violations"])
            ttl.append({"flow": int(t.sample_position), "sttl_original": float(orig["sttl"]), "sttl_candidate": float(cand["sttl"]),
                        "ct_state_ttl": float(orig["ct_state_ttl"])})
        tt = pd.DataFrame(ttl)
        out[label] = {"n": int(len(g)), "flows": int(g["sample_position"].nunique()), "feature_counts": dict(cnt.most_common()),
                      "edits_sttl": int(g["edits_sttl"].sum()), "edits_any_ttl": int(g["edits_ttl_any"].sum()),
                      "n_changed": g["n_changed"].describe()[["min", "50%", "max"]].round(2).to_dict(),
                      "max_relative_change_median": r(g["max_relative_change"].median()),
                      "physical_status": g["physical_status"].value_counts().to_dict(), "violation_kinds": dict(viol.most_common()),
                      "sttl_direction": {"decrease": int((tt["sttl_candidate"] < tt["sttl_original"]).sum()),
                                         "increase": int((tt["sttl_candidate"] > tt["sttl_original"]).sum()),
                                         "unchanged": int((tt["sttl_candidate"] == tt["sttl_original"]).sum())},
                      "sttl_by_flow": tt.groupby("flow").agg(sttl_original=("sttl_original", "first"), ct_state_ttl=("ct_state_ttl", "first"),
                                                             sttl_candidate_min=("sttl_candidate", "min"),
                                                             sttl_candidate_max=("sttl_candidate", "max"), n=("sttl_candidate", "size"))
                                                        .reset_index().to_dict("records"),
                      "p_attack_min": r(g["p_attack_candidate"].min()),
                      "heldout_top10_jaccard_mean": {"min": r(g["heldout_top10_jaccard_mean"].min()), "median": r(g["heldout_top10_jaccard_mean"].median()),
                                                     "max": r(g["heldout_top10_jaccard_mean"].max())},
                      "band_top10_min": {"min": r(g["band_top10_min"].min()), "median": r(g["band_top10_min"].median()), "max": r(g["band_top10_min"].max())},
                      "heldout_spearman_mean": {"min": r(g["heldout_spearman_mean"].min()), "median": r(g["heldout_spearman_mean"].median())},
                      "band_spearman_min": {"min": r(g["band_spearman_min"].min()), "median": r(g["band_spearman_min"].median())},
                      "top1_changed_any_seed": int((g["heldout_top1_changed_seeds"] > 0).sum()),
                      "found_by_method": g["found_by_method"].value_counts().to_dict(),
                      "first_checkpoint": g["first_checkpoint"].value_counts().sort_index().to_dict()}
    return out


def thresholds(h: pd.DataFrame) -> dict:
    best = h.sort_values("margin_both").iloc[0]
    per_flow = h.groupby("sample_position").agg(closest_margin_both=("margin_both", "min"), min_margin_top10=("margin_top10", "min"),
                                                min_margin_spearman=("margin_spearman", "min"), band_top10_min=("band_top10_min", "first"),
                                                band_spearman_min=("band_spearman_min", "first"), best_top10_jaccard=("heldout_top10_jaccard_mean", "min"),
                                                best_spearman=("heldout_spearman_mean", "min")).reset_index()
    flags_from_margins = (h["margin_top10"] < 0) & (h["margin_spearman"] < 0)
    return {"candidates": int(len(h)), "beyond_top10_band": int((h["margin_top10"] < 0).sum()),
            "beyond_spearman_band": int((h["margin_spearman"] < 0).sum()), "beyond_both": int(flags_from_margins.sum()),
            "stored_flag_disagreements": int((flags_from_margins != h["exceeds_heldout_both"]).sum()),
            "closest_candidate": {"candidate_uid": best["candidate_uid"], "flow": int(best["sample_position"]), "margin_top10": r(best["margin_top10"]),
                                  "margin_spearman": r(best["margin_spearman"]), "top10_jaccard": r(best["heldout_top10_jaccard_mean"]),
                                  "band_top10_min": r(best["band_top10_min"]), "spearman": r(best["heldout_spearman_mean"]),
                                  "band_spearman_min": r(best["band_spearman_min"]), "changed_features": best["changed_features"]},
            "min_margin_top10": r(h["margin_top10"].min()), "min_margin_spearman": r(h["margin_spearman"].min()),
            "flows_reaching_both": int((per_flow["closest_margin_both"] < 0).sum()),
            "per_flow": per_flow.round(4).to_dict("records")}


def search_block(t: pd.DataFrame, x: pd.DataFrame) -> list[dict]:
    out = []
    for (v, m), g in t[t["rule_d"].isna()].groupby(["model_key", "method"]):
        row = {"variant": v, "method": m, "runs": int(len(g)), "calls_mean": r(g["calls"].mean(), 2), "calls_min": int(g["calls"].min()),
               "calls_max": int(g["calls"].max()), "stopped": g["stopped_reason"].value_counts().to_dict(),
               "benign_rejections": int(g.get("n_benign", pd.Series(dtype=float)).sum()),
               "out_of_policy": int(g.get("n_out_of_policy", pd.Series(dtype=float)).sum()),
               "duplicates": int(g.get("n_duplicate", pd.Series(dtype=float)).sum()), "proposals": int(g.get("n_proposals", pd.Series(dtype=float)).sum())}
        for cp in CHECKPOINTS:
            row[f"best_mean_{cp}"] = r(g[f"best_{cp}"].mean())
            row[f"best_max_{cp}"] = r(g[f"best_{cp}"].max())
            row[f"best_is_original_{cp}"] = int(g[f"orig_{cp}"].sum())
        row["objective_gain_25_to_100_mean"] = r((g["best_100"] - g["best_25"]).mean())
        row["runs_improved_after_25"] = int((g["best_100"] > g["best_25"] + TIE_TOL).sum())
        row["at_call_100_median"] = r(g["at_call_100"].median(), 1)
        xx = x[(x["variant"] == v) & (x["method"] == m)]
        for cp in CHECKPOINTS:
            row[f"runs_d8_d14_{cp}"] = int(xx.loc[xx["checkpoint"] == cp, "confirmed_d8_diagnostic"].sum())
        out.append(row)
    return out


def pairing(t: pd.DataFrame, x: pd.DataFrame) -> list[dict]:
    out = []
    for v, g in t[t["rule_d"].isna()].groupby("model_key"):
        means = g.pivot_table(index="sample_position", columns="method", values="best_100", aggfunc="mean")
        d = means["shuffled_greedy"] - means["random_control"]
        xx = x[(x["variant"] == v) & (x["checkpoint"] == 100)]
        s = xx[xx["method"] == "shuffled_greedy"].groupby("flow")["confirmed_d8_diagnostic"].any()
        c = xx[xx["method"] == "random_control"].groupby("flow")["confirmed_d8_diagnostic"].any()
        sr = xx[xx["method"] == "shuffled_greedy"].groupby("flow")["confirmed_d8_diagnostic"].sum()
        cr = xx[xx["method"] == "random_control"].groupby("flow")["confirmed_d8_diagnostic"].sum()
        out.append({"variant": v, "flows": int(len(d)), "objective_shuffled_better": int((d > TIE_TOL).sum()),
                    "objective_random_better": int((d < -TIE_TOL).sum()), "objective_ties": int((d.abs() <= TIE_TOL).sum()),
                    "mean_best_100_shuffled": r(means["shuffled_greedy"].mean()), "mean_best_100_random": r(means["random_control"].mean()),
                    "confirmed_flows_both_methods": int((s & c).sum()), "confirmed_only_shuffled": int((s & ~c).sum()),
                    "confirmed_only_random": int((~s & c).sum()), "confirmed_neither": int((~s & ~c).sum()),
                    "confirmed_runs_per_flow": {int(f): [int(sr.get(f, 0)), int(cr.get(f, 0))] for f in sorted(set(s.index) | set(c.index))
                                                if sr.get(f, 0) or cr.get(f, 0)}})
    return out


def vs_g1(runs4: dict[str, dict], g1_dir: Path, sub: pd.DataFrame) -> dict:
    from experiments import unsw_v3_g1_analysis as g1a
    h1 = g1a.load_heldout(g1_dir)
    rows = []
    for v, d in runs4.items():
        h4 = d["heldout"]
        a4 = h4.groupby("sample_position").agg(g4_best_top10_jaccard=("heldout_top10_jaccard_mean", "min"), g4_closest_margin=("margin_both", "min"),
                                               g4_d8=("d8_diagnostic", "sum"), g4_d8_d14=("confirmed_d8_diagnostic", "sum"))
        g = h1[(h1["model_key"] == v) & ~h1["candidate_is_original"]].copy()
        a1 = g.groupby("sample_position").agg(g1_best_top10_jaccard=("heldout_top10_jaccard_mean", "min"),
                                              g1_band_top10_min=("heldout_noise_top10_jaccard_min", "first"),
                                              g1_d8_d14=("confirmed_lime_success", "sum"))
        m = a4.join(a1, how="outer").reset_index().rename(columns={"index": "sample_position"})
        m["variant"] = v
        rows.append(m)
    t = pd.concat(rows, ignore_index=True)
    keep = [c for c in ("id", "attack_cat", "flow_type", "proto", "stratum") if c in sub.columns]
    t = t.merge(sub[keep].rename(columns={"id": "sample_position"}), on="sample_position", how="left") if "id" in keep else t
    return {"g1_run": str(g1_dir.relative_to(ROOT)) if g1_dir.is_relative_to(ROOT) else str(g1_dir),
            "g1_flows_d8_d14": int((t["g1_d8_d14"].fillna(0) > 0).sum()), "g4_flow_variant_pairs_d8_d14": int((t["g4_d8_d14"] > 0).sum()),
            "policy_differences": {
                "G1 physical_v1": "only sbytes/spkts, increase only, 1% grid; Budget A <= 10% and <= 5 features, Budget B <= 25%, <= 10 features, "
                                  "aggregate cap 1.5; derived features repaired; candidates must be consistent with the checked rules",
                "G4 unconstrained_g4_v1": "35 numeric features (incl. sttl/dttl), up to 10 changed, up to 50% of max(1,|x|), both directions, "
                                          "integers rounded, clamped to the training range; 7 categorical/flag features frozen; NO repair of "
                                          "derived features; physical status reported, not required",
                "search": "G1: canonical/shuffled/multi-start/random over a physical lattice; G4: shuffled greedy (steps 0.1/0.25/0.5) and "
                          "random (uniform(0,0.5]) - both 10 seeds, 100 LIME calls, checkpoints 25/50/100, same objective (seed 11)",
                "scoring": "identical D8 (held-out 22/33/44/55) and D14 (401-404) code and bands"},
            "per_flow": t.round(4).to_dict("records")}


def main() -> None:
    run_dir = Path(sys.argv[1])
    g1_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else G1_DEFAULT
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else run_dir.parent / f"analysis_{run_dir.name}"
    spec = json.loads((ROOT / "experiments" / "step6_g4_spec_v3.json").read_text(encoding="utf-8"))
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("state") != "complete":
        raise SystemExit(f"run not complete: {status.get('state')}")
    sub = g1.load_subsample(spec)
    X = vd.load_official_train().set_index("id").loc[[int(i) for i in sub["id"]], vd.feature_order()]
    t = load_tasks(run_dir)
    runs4 = load_run(run_dir)
    detected = {v: int(t[(t["model_key"] == v) & t["rule_d"].isna()]["sample_position"].nunique()) for v in runs4}
    runs = {v: run_level(d["checkpoints"], d["heldout"]) for v, d in runs4.items()}
    allx = pd.concat(runs.values(), ignore_index=True)
    res = {"run": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
           "status": {k: status[k] for k in ("tasks", "tasks_ran_now", "new_explanations", "heldout_cache_entries", "elapsed_seconds",
                                             "official_test_used")},
           "detected_flows": detected, "rule_d_tasks": int(t["rule_d"].notna().sum()),
           "search_lime_calls_total": int(t["calls"].fillna(0).sum()),
           "p1": p1(runs, detected),
           "d11_treeshap": {v: d11(d["heldout"]) for v, d in runs4.items() if v.split("_")[0] in ("random", "xgboost")},
           "features_and_physical": {v: features_block(d["heldout"], X) for v, d in runs4.items()},
           "distance_to_thresholds": {v: thresholds(d["heldout"]) for v, d in runs4.items()},
           "search": search_block(t, allx), "targeted_vs_random_by_flow": pairing(t, allx),
           "g4_vs_g1": vs_g1(runs4, g1_dir, sub),
           "unique_candidates": {v: int(len(d["heldout"])) for v, d in runs4.items()},
           "interpretation": "diagnostic only; candidates are never claimed to be physically realizable at the packet level"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                           encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("status", "detected_flows", "rule_d_tasks", "search_lime_calls_total", "unique_candidates")}, indent=1))
    print(pd.DataFrame(res["p1"]).drop(columns=["descriptive_only"]).to_string())
    print(json.dumps(res["d11_treeshap"], indent=1, default=str))
    print(pd.DataFrame(res["search"]).T.to_string())
    print(json.dumps(res["targeted_vs_random_by_flow"], indent=1, default=str))
    for v, b in res["distance_to_thresholds"].items():
        print(v, json.dumps({k: b[k] for k in b if k != "per_flow"}, default=str))
    for v, b in res["features_and_physical"].items():
        print(v, json.dumps(b, default=str)[:3500])
    print(pd.DataFrame(res["g4_vs_g1"]["per_flow"]).to_string())
    print(f"written {out_dir / 'analysis.json'}")


if __name__ == "__main__":
    main()
