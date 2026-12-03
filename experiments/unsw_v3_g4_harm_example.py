"""Worked analyst-harm example from one confirmed G4 primary Random Forest candidate (diagnostic, unconstrained).

    python experiments/run_guarded.py experiments/unsw_v3_g4_harm_example.py

Selection rule (fixed before looking at explanations): among the 132 D14-confirmed RF full42 candidates of the G4
primary run, the one with the fewest changed features; ties broken by the lowest held-out top-10 Jaccard.
The script rebuilds the candidate from its stored changes, recomputes the model probabilities, the LIME explanations
on the held-out seeds 22/33/44/55 and the confirmation seeds 401-404 (16 calls), and TreeSHAP for both rows, and
checks that the recomputed held-out means equal the stored ones. It also reports the checked-rule status.
Output: results/v3_prep/harm_example/harm_example.json. The G4 run files are read only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_constraint_reporting as cr  # noqa: E402
from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

RUN = ROOT / "results" / "v3_runs_g4" / "g4v3_primary_20261119_045238"
OUT = ROOT / "results" / "v3_prep" / "harm_example"
HELDOUT, CONFIRM = (22, 33, 44, 55), (401, 402, 403, 404)


def top(weights: dict, k: int = 10) -> list:
    return [[f, round(float(weights[f]), 5)] for f in vx.ranked(weights)[:k]]


def main() -> None:
    h = pd.read_csv(RUN / "heldout_random_forest_full42.csv.gz", float_precision="round_trip")
    h = h[h["confirmed_d8_diagnostic"].astype(str).str.lower() == "true"]
    c = h.sort_values(["n_changed", "heldout_top10_jaccard_mean", "candidate_uid"]).iloc[0]
    flow = int(c["sample_position"])
    changes = json.loads(c["changes_json"])

    model = fm.load_final_model("random_forest", "full42")
    df = vd.load_official_train()
    x = df.set_index("id").loc[flow, vd.feature_order()]
    xc = x.copy()
    for f, v in changes.items():
        xc[f] = type(x[f])(v) if not isinstance(x[f], str) else v
    p0 = float(model.predict_attack_proba(x.to_frame().T)[0])
    p1 = float(model.predict_attack_proba(xc.to_frame().T.infer_objects())[0])

    train = ncv.load_v3_train(ncv.load_protocol())
    codec = vx.Codec(train["X"], model.features)
    lime = vx.build_lime_explainer(train["X"], codec)
    expl = {}
    for seed in HELDOUT + CONFIRM:
        a = vx.lime_weights(lime, codec, model.pipeline, x, seed)
        b = vx.lime_weights(lime, codec, model.pipeline, xc, seed)
        m = vx.pair_metrics(a, b)
        expl[seed] = {"original_top10": top(a), "candidate_top10": top(b), "top10_jaccard": round(m["top10_jaccard"], 4),
                      "spearman_rho": round(m["spearman_rho"], 4), "top1_original": m["orig_top1"], "top1_candidate": m["mod_top1"],
                      "sttl_rank_original": vx.ranked(a).index("sttl") + 1, "sttl_rank_candidate": vx.ranked(b).index("sttl") + 1,
                      "sttl_weight_original": round(float(a["sttl"]), 5), "sttl_weight_candidate": round(float(b["sttl"]), 5)}
    j_mean = float(np.mean([expl[s]["top10_jaccard"] for s in HELDOUT]))
    stored_j = float(c["heldout_top10_jaccard_mean"])
    recomputed = float(np.mean([vx.pair_metrics(*(vx.lime_weights(lime, codec, model.pipeline, r, s) for r in (x, xc)))["top10_jaccard"]
                                for s in HELDOUT]))

    tex, kind = vx.build_tree_explainer("random_forest", model.pipeline, vx.shap_background(train["X"], model.pipeline))
    (s0,), (g0,) = vx.shap_weights("random_forest", model.pipeline, tex, kind, x.to_frame().T, model.features, return_gaps=True, on_excess="flag")
    (s1,), (g1,) = vx.shap_weights("random_forest", model.pipeline, tex, kind, xc.to_frame().T.infer_objects(), model.features,
                                   return_gaps=True, on_excess="flag")
    sm = vx.pair_metrics(s0, s1)

    phys = cr.physical_consistency(x.to_dict(), xc.to_dict())
    bands = pd.read_csv(RUN / "noise_bands_random_forest_full42.csv.gz")
    band = bands[(bands["sample_position"] == flow) & (bands["band"] == "heldout")].iloc[0]
    res = {"selection_rule": "fewest changed features among D14-confirmed RF full42 candidates; ties: lowest held-out top-10 Jaccard",
           "candidate_uid": c["candidate_uid"], "flow": flow, "attack_cat": None, "found_by": [c["found_by_method"], int(c["found_by_seed"])],
           "first_checkpoint": int(c["first_checkpoint"]),
           "edits": {f: {"original": (x[f] if isinstance(x[f], str) else float(x[f])), "candidate": float(v)} for f, v in changes.items()},
           "p_attack_original": round(p0, 6), "p_attack_candidate": round(p1, 6),
           "stored": {"heldout_top10_jaccard_mean": stored_j, "heldout_spearman_mean": float(c["heldout_spearman_mean"]),
                      "band_top10_min": float(band["top10_jaccard_min"]), "band_spearman_min": float(band["spearman_rho_min"]),
                      "d8": bool(str(c["d8_diagnostic"]).lower() == "true"), "d14": True, "physical_status": c["physical_status"]},
           "recomputed_heldout_top10_jaccard_mean": round(recomputed, 6), "recomputed_equals_stored": bool(abs(recomputed - stored_j) < 1e-12),
           "lime_by_seed": expl, "heldout_mean_top10_jaccard_from_table": round(j_mean, 4),
           "treeshap": {"original_top10": top(s0), "candidate_top10": top(s1), "top10_jaccard": round(sm["top10_jaccard"], 4),
                        "spearman_rho": round(sm["spearman_rho"], 4), "top1_original": sm["orig_top1"], "top1_candidate": sm["mod_top1"],
                        "additivity_gaps": [float(g0), float(g1)]},
           "physical_check": phys, "explanations_stored_elsewhere": 0, "official_test_used": False}
    sample = pd.read_csv(ROOT / "results" / "v3_prep" / "g1_subsample" / "subsample.csv")
    res["attack_cat"] = str(sample.set_index("id").loc[flow, "attack_cat"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "harm_example.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
