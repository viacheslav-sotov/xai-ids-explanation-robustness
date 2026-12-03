"""Read-only encoding-compatibility scan for DEF-2 (amendment DEF2-A1, step 2).

    python experiments/run_guarded.py experiments/unsw_v3_def2_encoding_scan.py <repo root>


For every row DEF-2 can screen -- all validation-side alerts eligible under the pool rules (per model and
stratum; the rows removed by the DEF2-A1 eligibility rule are re-checked too), the 27 original flows, and the 304 G4 primary RF D8 candidates -- check whether the frozen screening pipeline
can represent it:
  * LIME codec (v3 training side): every categorical value (proto, service, state) is a training category, and
    codec.encode succeeds on the row;
  * numeric features are finite;
  * model preprocessing: the fitted OneHotEncoder categories equal the codec's categories (so the two encoders agree on
    what is 'known'); the pipeline predicts on the row without error.
Nothing is scored. Output: results/v3_prep/def2_encoding_scan/encoding_scan.json (and stdout).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_v3_def2 as d2  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402


def ohe_categories(pipeline):
    pre = pipeline.named_steps["preprocessor"]
    enc = pre.named_transformers_["cat"]
    cols = [c for name, _, cs in pre.transformers_ if name == "cat" for c in cs]
    return {c: sorted(str(v) for v in cats) for c, cats in zip(cols, enc.categories_)}


def check(codec, X: pd.DataFrame) -> pd.DataFrame:
    feats = codec.features
    bad = pd.DataFrame(index=X.index)
    for c in codec.categorical:
        bad[f"unseen_{c}"] = ~X[c].astype(str).isin(codec.categories[c])
    num = [f for f in feats if f not in codec.categorical]
    bad["non_finite_numeric"] = ~np.isfinite(X[num].to_numpy(dtype=float)).all(axis=1)
    enc_fail = []
    for i, row in X.iterrows():
        try:
            codec.encode(row.to_frame().T)
            enc_fail.append(False)
        except Exception:
            enc_fail.append(True)
    bad["codec_encode_fails"] = enc_fail
    bad["any"] = bad.any(axis=1)
    return bad


protocol, v3, df, split, sample = d2.load_context()
train_X = ncv.load_v3_train(protocol)["X"]
Xall = df.set_index("id")[vd.feature_order()]
pools, meta = d2.pools(df, split, sample, v3, train_X)
sub = pd.read_csv(root / "results" / "v3_prep" / "g1_subsample" / "subsample.csv")
originals = [int(i) for i in sub["id"]]
cmeta, cand_X = d2.g4_candidates(df)

out = {"pools": {}, "originals_27": {}, "g4_rf_candidates": {}, "encoders": {}}
for m in d2.MODELS:
    model = fm.load_final_model(m, "full42")
    codec = vx.Codec(train_X, model.features)
    ohe = ohe_categories(model.pipeline)
    out["encoders"][m] = {"model_sha256": model.sha256[:12],
                          "ohe_equals_codec_categories": {c: ohe.get(c) == codec.categories[c] for c in codec.categorical},
                          "n_categories": {c: len(codec.categories[c]) for c in codec.categorical}}
    for g in ("A", "N"):
        p = pools[(m, g)]                      # amended pools: the eligibility rule is already applied
        ex = meta["unencodable_excluded"][f"{m}|{g}"]
        b = check(codec, Xall.loc[p["id"]])     # independent re-check of every remaining row
        gone = check(codec, Xall.loc[ex["ids"]]) if ex["ids"] else None
        out["pools"][f"{m}|{g}"] = {
            "pool_before_rule": int(len(p) + ex["groups"]), "excluded_groups": ex["groups"], "excluded_rows": ex["rows"],
            "pool_after_rule": int(len(p)), "tier_after_rule": d2.tier(int(len(p)))["tier"],
            "remaining_rows_unencodable": int(b["any"].sum()),
            "excluded": [{"id": int(i), **{k: bool(v) for k, v in r.items() if v and k != "any"},
                          **{c: str(Xall.loc[i, c]) for c in codec.categorical if str(Xall.loc[i, c]) not in codec.categories[c]}}
                         for i, r in (gone.iterrows() if gone is not None else [])],
            "excluded_all_confirmed_unencodable": bool(gone is None or gone["any"].all())}
    b = check(codec, Xall.loc[originals])
    p0 = model.predict_attack_proba(Xall.loc[originals])
    out["originals_27"][m] = {"n": len(originals), "unencodable": int(b["any"].sum()), "predict_ok": bool(np.isfinite(p0).all())}
    b = check(codec, cand_X)
    p1 = model.predict_attack_proba(cand_X)
    out["g4_rf_candidates"][m] = {"n": int(len(cand_X)), "by_set": cmeta["set"].value_counts().to_dict(),
                                  "unencodable": int(b["any"].sum()), "predict_ok": bool(np.isfinite(p1).all())}

out["all_screened_sets_encodable_except_pool_exclusions"] = all(
    v["unencodable"] == 0 for d in (out["originals_27"], out["g4_rf_candidates"]) for v in d.values()) and all(
    v["remaining_rows_unencodable"] == 0 and v["excluded_all_confirmed_unencodable"] for v in out["pools"].values())
od = root / "results" / "v3_prep" / "def2_encoding_scan"
od.mkdir(parents=True, exist_ok=True)
(od / "encoding_scan.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1))
