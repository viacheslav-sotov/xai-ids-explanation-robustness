"""Historical-candidate transfer diagnostic (decision D-G4-7). OUTCOME-SELECTED and DESCRIPTIVE: separate from the G4 v3
primary experiment, never pooled with it and never counted. Run under the guard only after the primary G4 result is saved
and verified:

    python experiments/run_guarded.py experiments/unsw_v3_g4_transfer.py

Takes the three confirmed diagnostic successes of the original G4 pilot (XGBoost v2, validation position 15741 = official id
74771) and the three non-success controls used by the positive control PC-2, applies their saved feature changes to the v3
feature row of flow 74771 (v3 validation side, never trained on), and scores them under the pinned v3 XGBoost full42 model with
the v3 LIME explainer and the unchanged D8 (held-out 22/33/44/55) and D14 (401-404) code. The pilot run and the PC-2 result are
read only. Output: results/v3_runs_g4/transfer_flow74771/ (own explanation cache).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as runner  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_targeted_spoofing as ts  # noqa: E402
from experiments import unsw_v3_g4 as v4  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

PILOT = ROOT / "results" / "step6_g4_runs" / "g4_diagnostic_pilot_20261117_192235"
PC2 = ROOT / "results" / "v3_prep" / "g4_positive_control" / "positive_control.json"
OUT = ROOT / "results" / "v3_runs_g4" / "transfer_flow74771"
FLOW_ID, FLOW_POS = 74771, 15741
VARIANT = ("xgboost", "full42")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    watched = [PILOT / f for f in ("heldout_summary.csv", "heldout_cache.jsonl", "status.json", "run_config.json")] + [PC2]
    before = {str(p.relative_to(ROOT)): sha(p) for p in watched}
    spec = v4.load_spec()
    s = spec["search"]
    base = v4.load_base(spec)
    policy = g4.G4Policy(base)
    pc2 = json.loads(PC2.read_text(encoding="utf-8"))
    roles = {c["candidate_uid"]: c["role"] for c in pc2["candidates"]}
    summ = pd.read_csv(PILOT / "heldout_summary.csv")
    chosen = summ[summ["candidate_uid"].isin(roles)].copy()
    if len(chosen) != 6:
        raise SystemExit(f"expected the 6 PC-2 candidates, found {len(chosen)}")
    chosen["role"] = chosen["candidate_uid"].map(roles)

    v2_split = runner.guarded_split(ts.get_xai_data())
    v2_orig = v2_split["X_val"].iloc[[FLOW_POS]].iloc[0]
    sample = json.loads((ROOT / "experiments" / "step6_g1_spec_v3.json").read_text(encoding="utf-8"))
    df = vd.load_official_train().set_index("id")
    v3_orig = df.loc[FLOW_ID, vd.feature_order()].copy()
    feat_diff = [f for f in vd.feature_order() if str(v2_orig[f]) != str(v3_orig[f]) and not (
        isinstance(v3_orig[f], (int, float)) and float(v2_orig[f]) == float(v3_orig[f]))]
    protocol_v3 = ncv.load_protocol()
    train = ncv.load_v3_train(protocol_v3)
    in_train = bool(FLOW_ID in set(train.get("ids", []))) if "ids" in train else None
    in_v3_sample = FLOW_ID in set(sample["subsample"]["official_ids"])

    m = fm.load_final_model(*VARIANT)
    key = f"{VARIANT[0]}_{VARIANT[1]}"
    ex_ = v4.Explainers(train["X"], {key: m}, vx.ExplanationCache(OUT / "transfer_cache.jsonl"))
    p_orig = float(m.predict_attack_proba(v3_orig.to_frame().T)[0])
    cands, rows = [], []
    for r in chosen.sort_values(["role", "candidate_uid"]).itertuples():
        changes = json.loads(r.changes_json)
        cand = g4.apply_changes(v3_orig, changes)
        ok, why = policy.check(v3_orig, cand)
        p = float(m.predict_attack_proba(cand.to_frame().T)[0])
        phys = pr.physical_report(v3_orig, cand)
        uid = f"transfer:{r.candidate_uid}"
        rows.append({"candidate_uid": uid, "historical_uid": r.candidate_uid, "historical_role": r.role, "changes": changes,
                     "legal_under_g4_policy_v3_original": ok, "policy_reason": why, "p_attack_v3": p, "physical_status": phys["status"],
                     "violations": phys["violations"]})
        if p >= 0.5:
            cands.append({"candidate_uid": uid, "model_key": key, "sample_position": FLOW_ID, "original_row": v3_orig, "candidate_row": cand})
    key_fn = lambda row: vx.vector_key(row, vd.feature_order())  # noqa: E731
    ev = ho.evaluate_candidates(cands, ex_.cached, heldout_seeds=tuple(s["heldout_seeds"]), part_b_seeds=tuple(s["part_b_seeds"]),
                                search_seed=s["lime_search_seed"], key_fn=key_fn) if cands else {"summary": [], "bands": []}
    conf = ho.evaluate_candidates(cands, ex_.cached, heldout_seeds=tuple(s["confirmation_seeds"]), part_b_seeds=tuple(s["confirmation_seeds"]),
                                  search_seed=s["lime_search_seed"], key_fn=key_fn) if cands else {"summary": [], "bands": []}
    d8 = pd.DataFrame(ev["summary"]).set_index("candidate_uid") if cands else pd.DataFrame()
    d14 = pd.DataFrame(conf["summary"]).set_index("candidate_uid") if cands else pd.DataFrame()
    band = next((b for b in ev["bands"] if b["band"] == "heldout"), {})
    band14 = next((b for b in conf["bands"] if b["band"] == "heldout"), {})
    for row in rows:
        u = row["candidate_uid"]
        if u in d8.index:
            row.update({"heldout_top10_jaccard_mean": float(d8.loc[u, "heldout_top10_jaccard_mean"]),
                        "heldout_spearman_mean": float(d8.loc[u, "heldout_spearman_mean"]),
                        "band_top10_min": float(d8.loc[u, "heldout_noise_top10_jaccard_min"]), "band_spearman_min": band.get("spearman_rho_min"),
                        "d8_exceeds_both": bool(d8.loc[u, "exceeds_heldout_both"]),
                        "d14_top10_jaccard_mean": float(d14.loc[u, "heldout_top10_jaccard_mean"]),
                        "d14_spearman_mean": float(d14.loc[u, "heldout_spearman_mean"]),
                        "d14_band_top10_min": float(d14.loc[u, "heldout_noise_top10_jaccard_min"]), "d14_band_spearman_min": band14.get("spearman_rho_min"),
                        "d14_exceeds_both": bool(d14.loc[u, "exceeds_heldout_both"])})
            row["transfer_d8_d14"] = row["d8_exceeds_both"] and row["d14_exceeds_both"]
        else:
            row["transfer_d8_d14"] = False
    after = {str(p.relative_to(ROOT)): sha(p) for p in watched}
    hist = {c["candidate_uid"]: c for c in pc2["candidates"]}
    report = {"role": "historical-candidate transfer diagnostic (D-G4-7): OUTCOME-SELECTED, DESCRIPTIVE, separate from and never pooled "
                      "with the G4 v3 primary experiment; not a physical-validity claim",
              "flow": {"official_id": FLOW_ID, "v2_validation_position": FLOW_POS, "in_v3_27_flow_subsample": in_v3_sample,
                       "in_v3_training_ids": in_train, "v3_p_attack_original": p_orig,
                       "features_differing_v2_vs_v3_row": feat_diff, "sttl": float(v3_orig["sttl"]), "dttl": float(v3_orig["dttl"])},
              "model": {"variant": key, "sha256": m.sha256}, "seeds": {"heldout": s["heldout_seeds"], "part_b": s["part_b_seeds"],
                                                                     "confirmation": s["confirmation_seeds"]},
              "noise_band_heldout": {k: band.get(k) for k in ("top10_jaccard_min", "spearman_rho_min")},
              "noise_band_confirmation": {k: band14.get(k) for k in ("top10_jaccard_min", "spearman_rho_min")},
              "historical_v2_results": {u: {k: hist[u][k] for k in ("role", "heldout_top10_jaccard_mean", "band_top10_min",
                                                                       "heldout_spearman_mean", "pipeline_verdict_success")} for u in hist},
              "candidates": rows, "explanations_computed": len(ex_.cache.entries),
              "transferred_successes": sum(1 for r in rows if r["historical_role"] == "historical_success" and r["transfer_d8_d14"]),
              "controls_flagged": sum(1 for r in rows if r["historical_role"] != "historical_success" and r["transfer_d8_d14"]),
              "read_only_inputs_unchanged": before == after, "official_test_used": False}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transfer.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
