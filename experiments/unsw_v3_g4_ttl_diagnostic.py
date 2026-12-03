"""Why the G4 v3 Random Forest successes all edit sttl (descriptive, read-only; no new explanation is computed). Run under
the guard after the G4 analysis:

    python experiments/run_guarded.py experiments/unsw_v3_g4_ttl_diagnostic.py <G4 run dir> [<output json>]

Reports, using only the training side, the pinned models and the saved G4 outputs:
  1. the LIME quartile bin of sttl for the values seen in the G4 candidates (does 254 -> 255 cross a bin boundary?);
  2. the training distribution of sttl;
  3. split thresholds on sttl in the RF and XGBoost models, in particular between 254 and 255;
  4. per flow, the attack probability of each model for the original and for the original with only sttl set to 255;
  5. the saved G4 candidates grouped by how they edit sttl, with D8 / D14 counts per variant.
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

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

VARIANTS = [("random_forest", "full42"), ("xgboost", "full42"), ("mlp", "full42")]


def transformed_index(pipeline, feature: str) -> tuple[int | None, list[str]]:
    pre = pipeline[:-1]
    try:
        names = [str(n) for n in pre.get_feature_names_out()]
    except Exception:  # noqa: BLE001
        return None, []
    hits = [i for i, n in enumerate(names) if n == feature or n.endswith("__" + feature)]
    return (hits[0] if len(hits) == 1 else None), names


def thresholds(model_key: str, pipeline, feature: str) -> dict:
    idx, names = transformed_index(pipeline, feature)
    est = pipeline[-1]
    if idx is None:
        return {"found": False}
    vals = []
    if model_key == "random_forest":
        for t in est.estimators_:
            tr = t.tree_
            vals += tr.threshold[tr.feature == idx].tolist()
    elif model_key == "xgboost":
        df = est.get_booster().trees_to_dataframe()
        fname = {f"f{idx}", names[idx]}
        vals = df.loc[df["Feature"].isin(fname), "Split"].astype(float).tolist()
    else:
        return {"found": True, "transformed_index": idx, "note": "no split thresholds (MLP)"}
    v = np.asarray(vals, dtype=float)
    return {"found": True, "transformed_index": idx, "transformed_name": names[idx], "n_splits": int(len(v)),
            "n_splits_between_254_and_255": int(((v >= 254) & (v < 255)).sum()),
            "n_splits_at_or_above_250": int((v >= 250).sum()),
            "distinct_thresholds_at_or_above_250": sorted({round(float(x), 4) for x in v[v >= 250]})[:20]}


def main() -> None:
    run_dir = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run_dir.parent / f"analysis_{run_dir.name}" / "ttl_diagnostic.json"
    spec = json.loads((ROOT / "experiments" / "step6_g4_spec_v3.json").read_text(encoding="utf-8"))
    sub = g1.load_subsample(spec)
    flows = [int(i) for i in sub["id"]]
    X = vd.load_official_train().set_index("id").loc[flows, vd.feature_order()]
    train = ncv.load_v3_train(ncv.load_protocol())["X"]
    res: dict = {"training_sttl": {"n": int(len(train)), "top_values": {str(k): int(v) for k, v in train["sttl"].value_counts().head(12).items()},
                                   "quartiles": [float(q) for q in train["sttl"].quantile([0.25, 0.5, 0.75]).tolist()],
                                   "share_255": float((train["sttl"] == 255).mean()), "share_254": float((train["sttl"] == 254).mean())}}
    models = {f"{m}_{fs}": fm.load_final_model(m, fs) for m, fs in VARIANTS}
    lime = {}
    for v, m in models.items():
        codec = vx.Codec(train, m.features)
        expl = vx.build_lime_explainer(train, codec)
        j = codec.features.index("sttl")
        probe = pd.DataFrame([X.iloc[0]] * 4).reset_index(drop=True)
        probe["sttl"] = [62.0, 253.0, 254.0, 255.0]
        bins = expl.discretizer.discretize(codec.encode(probe))[:, j]
        lime[v] = {"sttl_bin_names": list(expl.discretizer.names[j]), "bin_of": {str(int(s)): int(b) for s, b in zip(probe["sttl"], bins)}}
    res["lime_sttl_bins"] = lime
    res["sttl_thresholds"] = {v: thresholds(v.rsplit("_", 1)[0], m.pipeline, "sttl") for v, m in models.items()}
    rows = []
    for f in flows:
        o = X.loc[f].copy()
        e = o.copy()
        e["sttl"] = 255.0
        row = {"flow": f, "attack_cat": sub.set_index("id").loc[f].get("attack_cat"), "proto": o["proto"], "state": o["state"],
               "sttl": float(o["sttl"]), "dttl": float(o["dttl"]), "ct_state_ttl": float(o["ct_state_ttl"])}
        for v, m in models.items():
            p = m.predict_attack_proba(pd.DataFrame([o, e]))
            row[f"p_{v}_orig"], row[f"p_{v}_sttl255"] = round(float(p[0]), 6), round(float(p[1]), 6)
        rows.append(row)
    res["flows"] = rows
    groups = {}
    for f in sorted(run_dir.glob("heldout_*.csv.gz")):
        if f.name.startswith("heldout_per_seed_"):
            continue
        v = f.name[len("heldout_"):-len(".csv.gz")]
        h = pd.read_csv(f)
        orig_sttl = h["sample_position"].map(X["sttl"])
        cand_sttl = [json.loads(c).get("sttl") for c in h["changes_json"]]
        h["sttl_edit"] = [("unchanged" if c is None else f"{int(o)}->{int(c)}" if c in (255.0, 254.0) else
                           ("up" if c > o else "down")) for o, c in zip(orig_sttl, cand_sttl)]
        h["only_sttl"] = h["changed_features"] == "sttl"
        g = h.groupby("sttl_edit").agg(candidates=("candidate_uid", "size"), d8=("d8_diagnostic", "sum"),
                                       d8_d14=("confirmed_d8_diagnostic", "sum"), flows=("sample_position", "nunique"))
        single = h[h["only_sttl"]][["sample_position", "changes_json", "heldout_top10_jaccard_mean", "heldout_spearman_mean",
                                    "d8_diagnostic", "confirmed_d8_diagnostic", "physical_status", "p_attack_candidate"]]
        groups[v] = {"by_sttl_edit": g.reset_index().to_dict("records"), "sttl_only_candidates": single.round(4).to_dict("records")}
    res["candidates_by_sttl_edit"] = groups
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("training_sttl", "lime_sttl_bins", "sttl_thresholds")}, indent=1, default=str))
    print(pd.DataFrame(rows).to_string())
    for v, g in groups.items():
        print(v)
        print(pd.DataFrame(g["by_sttl_edit"]).to_string())
        print(pd.DataFrame(g["sttl_only_candidates"]).to_string())
    print(f"written {out}")


if __name__ == "__main__":
    main()
