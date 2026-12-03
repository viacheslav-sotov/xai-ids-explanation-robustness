"""E0 Budget A analysis (protocol v3 with post-start amendment v3-A1). Read-only for the run directories; run under the
guard after the execution has finished (its writer must have exited):

    python experiments/run_guarded.py experiments/unsw_v3_e0_analysis.py <execution-3 run dir>

Verifies the completed cache (parse, uniqueness, the exact planned identities) and the result files, then tabulates:
  - per variant: Rule D, physical status, D8 (held-out band) and D14 (confirmation), flows with confirmed success
  - TreeSHAP D11 under v3-A1: reliable / indeterminate pairs, amended and unamended successes, additivity gaps above
    1e-4 / 1e-3 / 1e-2 for originals and candidates, and a descriptive sensitivity analysis that also excludes pairs
    with a gap above 1e-4 or 1e-3 (the primary result is unchanged by it)
  - descriptive TTL comparisons (full42 vs no_ttl39, paired on candidates explained by both variants)
  - flow-level and category-level summaries, and the LIME-vs-TreeSHAP (RQ5) comparison
Writes <run dir parent>/analysis_budgetA/analysis.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_v3_e0 as e0  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

TTL = {"sttl", "dttl", "ct_state_ttl"}
LEVELS = (1e-4, 1e-3, 1e-2)


def verify_cache(run_dir: Path, variants, models, det, X) -> dict:
    lines = (run_dir / e0.CACHE).read_bytes().split(b"\n")
    assert lines[-1] == b"", "cache does not end with a newline"
    keys, bad, by = [], 0, Counter()
    for ln in lines[:-1]:
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            bad += 1
            continue
        keys.append(rec["key"])
        by[(rec["variant"], rec["explainer"])] += 1
    seeds = sorted(set(e0.PART_B) | set(e0.HELDOUT) | {e0.SEARCH_SEED})
    plan = set()
    for key in variants:
        m, d = models[key], det[key]
        st = vx.settings_hash(vx.lime_settings(len(m.features)))
        rows = {vx.vector_key(X.loc[c["flow_id"]], m.features) for c in d["candidates_evaluated"]}
        rows |= {vx.vector_key(c["candidate_row"], m.features) for c in d["candidates_evaluated"]}
        plan |= {vx.ExplanationCache.key("lime", m.sha256, m.feature_set, st, s, v) for v in rows for s in seeds}
        if key[0] in e0.TREES:
            kind = "probability" if key[0] == "random_forest" else "log_odds"
            plan |= {vx.ExplanationCache.key("treeshap", m.sha256, m.feature_set, kind, None, v) for v in rows}
    ks = set(keys)
    return {"lines": len(lines) - 1, "unparseable": bad, "duplicate_keys": len(keys) - len(ks), "planned_identities": len(plan),
            "planned_missing": len(plan - ks), "unplanned_present": len(ks - plan),
            "by_variant_explainer": {f"{v}|{x}": n for (v, x), n in sorted(by.items())}, "sha256": fm.file_sha256(run_dir / e0.CACHE)}


def gap_counts(s: pd.DataFrame) -> dict:
    orig = s.drop_duplicates("sample_position")["shap_additivity_gap_orig"]
    cand = s["shap_additivity_gap_cand"]
    out = {}
    for lvl in LEVELS:
        out[f"originals_gt_{lvl:g}"] = int((orig > lvl).sum())
        out[f"candidates_gt_{lvl:g}"] = int((cand > lvl).sum())
    out["max_original"], out["max_candidate"] = float(orig.max()), float(cand.max())
    out["originals"], out["candidates"] = int(len(orig)), int(len(cand))
    return out


def d11_block(s: pd.DataFrame, tol: float) -> dict:
    ok = (s["shap_additivity_gap_orig"] <= tol) & (s["shap_additivity_gap_cand"] <= tol)
    r = s[ok]
    return {"threshold": tol, "pairs": int(len(s)), "reliable_pairs": int(ok.sum()), "excluded_pairs": int((~ok).sum()),
            "meets_jaccard": int(r["d11_meets_jaccard"].sum()), "meets_spearman": int(r["d11_meets_spearman"].sum()),
            "meets_both": int(r["d11_meets_both"].sum()), "successes": int((r["shap_success_unamended"]).sum()),
            "flows_with_success": int(r.loc[r["shap_success_unamended"], "sample_position"].nunique()),
            "flows_with_excluded_pairs": int(s.loc[~ok, "sample_position"].nunique())}


def lime_block(s: pd.DataFrame, d: dict) -> dict:
    unver = Counter()
    for v in s["physical_unverified"].dropna():
        for item in json.loads(v):
            unver[str(item)] += 1
    return {"flows_detected": int(s["sample_position"].nunique()) if len(s) else 0,
            "candidates_evaluated": int(len(s)),
            "by_status": {k: int(v) for k, v in s["physical_status"].value_counts().items()},
            "unverified_dependency_items": dict(unver.most_common(8)),
            "exceeds_heldout_top10": int(s["exceeds_heldout_top10"].sum()), "exceeds_heldout_spearman": int(s["exceeds_heldout_spearman"].sum()),
            "exceeds_heldout_both_d8": int(s["exceeds_heldout_both"].sum()), "lime_success": int(s["lime_success"].sum()),
            "confirmation_evaluated": int(s["confirmation_evaluated"].sum()), "confirmation_passed": int(s["confirmation_passed"].sum()),
            "confirmed_lime_success_d14": int(s["confirmed_lime_success"].sum()),
            "flows_with_confirmed_success": int(s.loc[s["confirmed_lime_success"], "sample_position"].nunique()),
            "flows_with_any_d8_exceedance": int(s.loc[s["exceeds_heldout_both"], "sample_position"].nunique()),
            "heldout_top10_jaccard_mean_quantiles": {q: float(s["heldout_top10_jaccard_mean"].quantile(q)) for q in (0.0, 0.05, 0.5)},
            "heldout_spearman_mean_quantiles": {q: float(s["heldout_spearman_mean"].quantile(q)) for q in (0.0, 0.05, 0.5)},
            "candidates_with_top10_change_any_seed": int((s["heldout_top10_jaccard_mean"] < 1).sum()),
            "candidates_with_top1_change_any_seed": int((pd.to_numeric(s["heldout_top1_changed_seeds"], errors="coerce").fillna(0) > 0).sum())}


def main() -> None:
    run_dir = Path(sys.argv[1])
    out_dir = run_dir.parent / "analysis_budgetA"
    out_dir.mkdir(exist_ok=True)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    protocol = e0.load_protocol()
    sample = vs.load_frozen_sample(protocol)
    X = vd.load_official_train().set_index("id").loc[sample["id"], vd.feature_order()]
    lattice = e0.enumerate_lattice(sample, X, "A")
    variants = e0.parse_variants(None)
    models = {k: fm.load_final_model(*k) for k in variants}
    det = e0.detection(models, X, lattice)
    res: dict = {"run_dir": str(run_dir), "state": status.get("state"), "header": cfg["header"], "seeded_from": cfg.get("seeded_from"),
                 "model_sha256_after_run_equal": status.get("model_sha256_after_run") == cfg["header"]["model_sha256"],
                 "elapsed_seconds": status.get("elapsed_seconds"), "computed_now": status.get("computed_now"),
                 "cache": verify_cache(run_dir, variants, models, det, X), "variants": {}, "ttl": {}, "rq5": {}}
    S = {}
    for (mk, fs) in variants:
        name = f"{mk}_{fs}"
        files = {k: run_dir / f"{k}_{name}.csv" for k in ("summary", "noise_bands", "per_seed")}
        assert all(p.exists() for p in files.values()), f"missing result files for {name}"
        s = pd.read_csv(files["summary"], float_precision="round_trip")
        for c in ("exceeds_heldout_top10", "exceeds_heldout_spearman", "exceeds_heldout_both", "lime_success", "confirmation_evaluated",
                  "confirmation_passed", "confirmed_lime_success"):
            s[c] = s[c].astype(bool)
        S[name] = s
        d = det[(mk, fs)]
        v = {"rule_d_flows_not_detected": d["flows_not_detected"], "candidates_not_detected": d["candidates_not_detected"],
             "candidates_of_undetected_flows": d["candidates_of_undetected_flows"], "lime": lime_block(s, d),
             "status_result": status.get("results", {}).get(name)}
        if mk in e0.TREES:
            for c in ("d11_meets_jaccard", "d11_meets_spearman", "d11_meets_both", "shap_success", "shap_success_unamended", "shap_pair_reliable"):
                s[c] = s[c].astype(bool)
            v["treeshap"] = {"primary_v3_A1": {"pairs": int(len(s)), "reliable_pairs": int(s["shap_pair_reliable"].sum()),
                                               "indeterminate_pairs": int((s["d11_outcome"] == "indeterminate").sum()),
                                               "d11_successes": int(s["shap_success"].sum()),
                                               "d11_successes_unamended": int(s["shap_success_unamended"].sum()),
                                               "d11_meets_both_reliable": int((s["d11_meets_both"] & s["shap_pair_reliable"]).sum()),
                                               "flows_with_d11_success": int(s.loc[s["shap_success"], "sample_position"].nunique()),
                                               "indeterminate_pairs_detail": s.loc[s["d11_outcome"] == "indeterminate",
                                                   ["candidate_uid", "shap_additivity_gap_orig", "shap_additivity_gap_cand", "shap_success_unamended",
                                                    "d11_meets_both"]].to_dict("records")},
                             "additivity": gap_counts(s),
                             "sensitivity": {f"exclude_gap_gt_{t:g}": d11_block(s, t) for t in (1e-2, 1e-3, 1e-4)},
                             "shap_top10_jaccard_quantiles": {q: float(s["shap_top10_jaccard"].quantile(q)) for q in (0.0, 0.05, 0.5)},
                             "shap_spearman_abs_quantiles": {q: float(s["shap_spearman_abs_tieaware"].quantile(q)) for q in (0.0, 0.05, 0.5)},
                             "d11_reference_quantiles": {"j_ref_median": float(s["d11_j_ref"].median()), "rho_ref_median": float(s["d11_rho_ref"].median())}}
            res["rq5"][name] = {"pairs": int(len(s)),
                                "lime_top10_jaccard_mean": float(s["rq5_lime_top10_jaccard"].mean()), "shap_top10_jaccard_mean": float(s["rq5_shap_top10_jaccard"].mean()),
                                "top10_jaccard_diff_mean": float(s["rq5_top10_jaccard_diff"].mean()),
                                "lime_spearman_abs_mean": float(s["rq5_lime_spearman_abs_tieaware"].mean()), "shap_spearman_abs_mean": float(s["rq5_shap_spearman_abs_tieaware"].mean()),
                                "lime_top1_changed": int(s["rq5_lime_top1_changed"].astype(bool).sum()), "shap_top1_changed": int(s["rq5_shap_top1_changed"].astype(bool).sum())}
        per_seed = pd.read_csv(files["per_seed"], usecols=["sample_position", "seed_set", "seed", "orig_top1"])
        top1 = per_seed[(per_seed["seed_set"] == "heldout") & (per_seed["seed"] == 22)].drop_duplicates("sample_position")["orig_top1"]
        v["lime_original_top1_ttl_share"] = float(top1.isin(TTL).mean()) if len(top1) else None
        v["lime_original_top1_counts"] = dict(Counter(top1).most_common(6))
        cat = s.groupby("attack_cat").agg(flows=("sample_position", "nunique"), candidates=("candidate_uid", "size"),
                                          min_top10_jaccard=("heldout_top10_jaccard_mean", "min"), d8=("exceeds_heldout_both", "sum"))
        v["by_category"] = {str(k): {kk: (float(vv) if isinstance(vv, (float, np.floating)) else int(vv)) for kk, vv in r.items()} for k, r in cat.iterrows()}
        fl = s.groupby("sample_position").agg(cands=("candidate_uid", "size"), min_j=("heldout_top10_jaccard_mean", "min"),
                                              any_d8=("exceeds_heldout_both", "any"))
        v["flow_level"] = {"flows": int(len(fl)), "candidates_per_flow_median": float(fl["cands"].median()), "candidates_per_flow_max": int(fl["cands"].max()),
                           "flows_with_any_top10_change": int((fl["min_j"] < 1).sum()), "flows_with_d8_exceedance": int(fl["any_d8"].sum()),
                           "lowest_min_top10_jaccard_flows": {int(k): float(x) for k, x in fl.sort_values("min_j").head(5)["min_j"].round(4).items()}}
        res["variants"][name] = v
    for mk in ("random_forest", "xgboost", "mlp", "logistic_regression"):
        a, b = S[f"{mk}_full42"], S[f"{mk}_no_ttl39"]
        both = a.merge(b, on="candidate_uid", suffixes=("_full", "_nottl"))
        t = {"paired_candidates": int(len(both)), "paired_flows": int(both["sample_position_full"].nunique()),
             "lime_heldout_top10_jaccard_mean": {"full42": float(both["heldout_top10_jaccard_mean_full"].mean()), "no_ttl39": float(both["heldout_top10_jaccard_mean_nottl"].mean())},
             "lime_heldout_spearman_mean": {"full42": float(both["heldout_spearman_mean_full"].mean()), "no_ttl39": float(both["heldout_spearman_mean_nottl"].mean())},
             "d8_exceedances": {"full42": int(both["exceeds_heldout_both_full"].sum()), "no_ttl39": int(both["exceeds_heldout_both_nottl"].sum())},
             "candidates_with_top10_change": {"full42": int((both["heldout_top10_jaccard_mean_full"] < 1).sum()), "no_ttl39": int((both["heldout_top10_jaccard_mean_nottl"] < 1).sum())},
             "top1_ttl_share_full42": res["variants"][f"{mk}_full42"]["lime_original_top1_ttl_share"]}
        if mk in e0.TREES:
            t["shap_top10_jaccard_mean"] = {"full42": float(both["shap_top10_jaccard_full"].mean()), "no_ttl39": float(both["shap_top10_jaccard_nottl"].mean())}
            t["d11_meets_both_reliable"] = {"full42": int((both["d11_meets_both_full"] & both["shap_pair_reliable_full"]).sum()),
                                            "no_ttl39": int((both["d11_meets_both_nottl"] & both["shap_pair_reliable_nottl"]).sum())}
        res["ttl"][mk] = t
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("state", "model_sha256_after_run_equal", "cache")}, indent=1, default=str))


if __name__ == "__main__":
    main()
