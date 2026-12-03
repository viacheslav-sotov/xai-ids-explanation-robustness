"""Diagnostic: ulp-level score differences and own-T flag sensitivity for all adaptive successes (read-only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
from experiments import unsw_def2_adaptive_audit as au
from experiments import unsw_nested_cv as ncv
from experiments import unsw_v3_def2 as def2
from src.unsw import v3_data as vd
from src.unsw import v3_explain as vx
run = Path(sys.argv[1])
h = pd.read_csv(run / "heldout_random_forest_full42.csv.gz", float_precision="round_trip")
rs = pd.read_csv(run / "rescreen_random_forest_full42.csv.gz", float_precision="round_trip").set_index("candidate_uid")
X = vd.load_official_train().set_index("id")[vd.feature_order()]
th = json.loads((au.DEF2_RUN / "thresholds.json").read_text(encoding="utf-8"))["models"]["random_forest"]
own_t = au.OwnT(th["transform"]["fit_sorted"])
train = ncv.load_v3_train(ncv.load_protocol())
m_, lime, codec, tex, kind = def2.explainers("random_forest", train["X"])
mx, flips, rows = 0.0, 0, []
for _, r in h[h["d8_diagnostic"].astype(bool)].iterrows():
    c = au.apply(X.loc[int(r["sample_position"])].copy(), json.loads(r["changes_json"]))
    ws = [vx.lime_weights(lime, codec, m_.pipeline, c, s) for s in au.SCREEN]
    (sw,), _ = vx.shap_weights("random_forest", m_.pipeline, tex, kind, c.to_frame().T.infer_objects(), m_.features, return_gaps=True, on_excess="flag")
    s = au.own_scores(ws, sw)
    d = {k: s[k] - rs.loc[r["candidate_uid"], f"defender_{k}"] for k in s}
    mx = max(mx, *(abs(v) for v in d.values()))
    t = own_t.T(s)
    flip = (t > 0.995) != bool(rs.loc[r["candidate_uid"], "defender_flagged"])
    flips += flip
    rows.append((r["candidate_uid"][-12:], bool(r["adaptive_success"]), round(rs.loc[r["candidate_uid"], "defender_T"], 4), round(t, 4), flip))
print("D8 candidates", len(rows), "max score diff", mx, "own-T flag flips", flips)
for x in rows:
    if x[4] or x[2] != x[3]:
        print(x)
