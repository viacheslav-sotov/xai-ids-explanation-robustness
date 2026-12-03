"""Diagnostic: per-component differences of the audit's A8 fresh recomputation (read-only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from experiments import unsw_def2_adaptive_audit as au
from experiments import unsw_nested_cv as ncv
from experiments import unsw_v3_def2 as def2
from src.unsw import v3_data as vd
from src.unsw import v3_explain as vx
run = Path(sys.argv[1])
recs = {}
for p in sorted((run / "tasks").glob("*.json")):
    r = json.loads(p.read_text(encoding="utf-8")); recs[r["task_id"]] = r
sel = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]["selection"]
X = vd.load_official_train().set_index("id")[vd.feature_order()].loc[sel["flows"]]
th = json.loads((au.DEF2_RUN / "thresholds.json").read_text(encoding="utf-8"))["models"]["random_forest"]
own_t = au.OwnT(th["transform"]["fit_sorted"])
train = ncv.load_v3_train(ncv.load_protocol())
m_, lime, codec, tex, kind = def2.explainers("random_forest", train["X"])
rng = np.random.default_rng(2026)
pool = [(tid, i) for tid, r in recs.items() for i in range(len(r["history"]))]
for j in rng.choice(len(pool), size=10, replace=False):
    tid, i = pool[int(j)]
    r = recs[tid]; e = r["history"][i]
    o = X.loc[r["sample_position"]].copy(); c = au.apply(o, e["changes"])
    obj = au.objective(vx.lime_weights(lime, codec, m_.pipeline, o, 11), vx.lime_weights(lime, codec, m_.pipeline, c, 11))
    ws = [vx.lime_weights(lime, codec, m_.pipeline, c, s) for s in au.SCREEN]
    (sw,), _ = vx.shap_weights("random_forest", m_.pipeline, tex, kind, c.to_frame().T.infer_objects(), m_.features, return_gaps=True, on_excess="flag")
    s = au.own_scores(ws, sw)
    sc = def2.screen("random_forest", m_, lime, codec, tex, kind, c.to_frame().T.infer_objects())
    print(tid, i, "obj", round(obj - e["score"], 12), "T", round(own_t.T(s) - e["T"], 12),
          {k: (round(s[k], 6), round(e["scores"][k], 6), round(float(sc[k].iloc[0]), 6)) for k in s})
