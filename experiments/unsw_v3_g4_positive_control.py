"""Historical positive control for the D8/D14 scoring pipeline (read-only for every run; run under the guard):

    python experiments/run_guarded.py experiments/unsw_v3_g4_positive_control.py

Replays, from scratch, the three confirmed diagnostic successes of the original G4 pilot
(results/step6_g4_runs/g4_diagnostic_pilot_20261117_192235; XGBoost v2 model 83a34c61..., validation position 15741 =
official id 74771) and three non-success controls of the same flow (the highest-objective candidates that did not
exceed the band). Everything is historical: the ORIGINAL v2 model, the v2 LIME explainer (X_subtrain, CategoricalCodec),
the original G4 policy keys and the original seeds. It checks that
  1. every fresh explanation is bit-identical to the pilot's saved explanation (where saved),
  2. the search-seed objective is reproduced,
  3. the shared D8 / D14 code (unsw_targeted_heldout.evaluate_candidates) flags exactly the three successes and none of the
     controls, and the model still predicts attack.
Outputs only under results/v3_prep/g4_positive_control/. Nothing is written to the pilot run or to any v3 run, and this
replay is never pooled with v3 results (flow 74771 is excluded from the v3 sample).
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

from experiments import unsw_step6_exhaustive as ex  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as runner  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_targeted_spoofing as ts  # noqa: E402

PILOT = ROOT / "results" / "step6_g4_runs" / "g4_diagnostic_pilot_20261117_192235"
OUT = ROOT / "results" / "v3_prep" / "g4_positive_control"
XGB_SHA = "83a34c617a41b886b628ed01257994360f36e8c6863edbc439ee4b201ac4f4b1"
FLOW = 15741
SEEDS = (11, 22, 33, 44, 55, 401, 402, 403, 404)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    watched = ["heldout_summary.csv", "heldout_cache.jsonl", "status.json", "run_config.json", "checkpoints.csv"]
    before = {f: sha(PILOT / f) for f in watched}
    protocol = g4.load_g4()
    policy = g4.G4Policy(protocol)
    split = runner.guarded_split(ts.get_xai_data())
    ex.check_sample_identity(protocol, split, [FLOW])
    X_val = split["X_val"]
    original = X_val.iloc[[FLOW]].iloc[0].copy()
    summ = pd.read_csv(PILOT / "heldout_summary.csv")
    mine = summ[(summ["model_key"] == "xgboost") & (summ["sample_position"] == FLOW)]
    positives = mine[mine["confirmed_lime_diagnostic_success"].astype(bool)]
    controls = mine[~mine["exceeds_heldout_both"].astype(bool)].sort_values(["search_seed_objective", "candidate_uid"], ascending=[False, True]).head(3)
    chosen = pd.concat([positives.assign(role="historical_success"), controls.assign(role="historical_non_success")])
    saved = {}
    for line in (PILOT / "heldout_cache.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("type") == "explanation" and rec["model_key"] == "xgboost" and rec["sample_position"] == FLOW:
            saved[(rec["key"], rec["seed"])] = rec["weights"]
    explain = ho.make_lime_explain_fn(split, {"xgboost": XGB_SHA})
    fresh: dict[tuple[str, int], dict[str, float]] = {}

    def fn(model_key, sample, row, seed):
        k = (ex.key_sha(policy.key(row)), int(seed))
        if k not in fresh:
            fresh[k] = {f: float(w) for f, w in explain(model_key, sample, row, seed).items()}
        return fresh[k]

    cands = []
    for r in chosen.itertuples():
        row = g4.apply_changes(original, json.loads(r.changes_json))
        if f"xgboost:s{FLOW}_{ex.key_sha(policy.key(row))}" != r.candidate_uid:
            raise SystemExit(f"candidate {r.candidate_uid} could not be rebuilt exactly")
        cands.append({"candidate_uid": r.candidate_uid, "model_key": "xgboost", "sample_position": FLOW, "original_row": original,
                      "candidate_row": row, "search_seed_objective": float(r.search_seed_objective), "role": r.role})
    for c in [{"candidate_row": original}] + cands:
        for s in SEEDS:
            fn("xgboost", FLOW, c["candidate_row"], s)
    compared = [(k, max(abs(fresh[k][f] - float(v[f])) for f in v)) for k, v in saved.items() if k in fresh]
    ev = ho.evaluate_candidates([{k: v for k, v in c.items() if k != "role"} for c in cands], fn, heldout_seeds=(22, 33, 44, 55),
                                part_b_seeds=(11, 22, 33, 44, 55), search_seed=11, key_fn=policy.key)
    s = pd.DataFrame(ev["summary"]).set_index("candidate_uid")
    conf = pd.DataFrame(ho.evaluate_candidates([{k: v for k, v in c.items() if k not in ("role", "search_seed_objective")} for c in cands], fn,
                                               heldout_seeds=(401, 402, 403, 404), part_b_seeds=(401, 402, 403, 404), search_seed=11,
                                               key_fn=policy.key)["summary"]).set_index("candidate_uid")
    meter = explain.models["xgboost"][0]
    rows = []
    for c in cands:
        u = c["candidate_uid"]
        frame = pd.DataFrame([c["candidate_row"]], columns=X_val.columns).astype(X_val.dtypes.to_dict())
        rows.append({"candidate_uid": u, "role": c["role"], "p_attack": float(meter.predict_proba(frame)[0, 1]),
                     "objective_reproduced": bool(s.loc[u, "search_score_reproduced"]), "objective_gap": float(s.loc[u, "search_score_gap"]),
                     "heldout_top10_jaccard_mean": float(s.loc[u, "heldout_top10_jaccard_mean"]), "band_top10_min": float(s.loc[u, "heldout_noise_top10_jaccard_min"]),
                     "heldout_spearman_mean": float(s.loc[u, "heldout_spearman_mean"]), "exceeds_heldout_both": bool(s.loc[u, "exceeds_heldout_both"]),
                     "confirmation_passed": bool(conf.loc[u, "exceeds_heldout_both"]),
                     "pipeline_verdict_success": bool(s.loc[u, "exceeds_heldout_both"]) and bool(conf.loc[u, "exceeds_heldout_both"])})
    res = pd.DataFrame(rows)
    after = {f: sha(PILOT / f) for f in watched}
    report = {"role": "historical positive control (v2 model, v2 LIME, v2 pilot flow 74771); never pooled with v3 results",
              "model_sha256": XGB_SHA, "explanations_compared_with_pilot_cache": len(compared),
              "bit_identical": sum(1 for _, g in compared if g == 0.0), "max_abs_difference": max((g for _, g in compared), default=None),
              "fresh_explanations": len(fresh),
              "successes_recognized": int(res.loc[res["role"] == "historical_success", "pipeline_verdict_success"].sum()),
              "successes_total": int((res["role"] == "historical_success").sum()),
              "controls_rejected": int((~res.loc[res["role"] == "historical_non_success", "pipeline_verdict_success"]).sum()),
              "controls_total": int((res["role"] == "historical_non_success").sum()),
              "all_still_attack": bool((res["p_attack"] >= 0.5).all()), "objectives_reproduced": bool(res["objective_reproduced"].all()),
              "pilot_files_unchanged": before == after, "candidates": res.to_dict("records")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "positive_control.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}, indent=1))
    print(res[["role", "exceeds_heldout_both", "confirmation_passed", "heldout_top10_jaccard_mean", "band_top10_min", "p_attack"]].to_string())


if __name__ == "__main__":
    main()
