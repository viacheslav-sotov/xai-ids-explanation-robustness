"""Focused smoke test of the DEF2-A1 eligibility rule on the real data (no scoring).

    python experiments/run_guarded.py experiments/unsw_v3_def2_unseen_smoke.py

1. The amended pools exclude every alert the frozen pipeline cannot encode, and record the excluded ids.
2. Real pool rows altered to carry a categorical value never seen in training (proto, service or state), or a
   non-finite numeric value, are rejected by the rule.
3. The calibration pre-flight on the first, failed draw (def2_20261120_055101) stops with EncodingStop before any
   row is scored (screen is replaced by a function that fails if called).
Output: results/v3_prep/def2_encoding_scan/unseen_smoke.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_v3_def2 as d2  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

FAILED_RUN = d2.RUNS / "def2_20261120_055101"


def main() -> None:
    protocol, v3, df, split, sample = d2.load_context()
    train_X = ncv.load_v3_train(protocol)["X"]
    Xall = df.set_index("id")[vd.feature_order()]
    P, meta = d2.pools(df, split, sample, v3, train_X)
    codecs = {m: vx.Codec(train_X, fm.load_final_model(m, "full42").features) for m in d2.MODELS}
    out = {"pools": {f"{m}|{g}": {"pool": int(len(p)), "tier": d2.tier(len(p))["tier"],
                                  "all_screenable": bool(d2.screenable_mask(codecs[m], Xall.loc[p["id"]]).all())}
                     for (m, g), p in P.items()},
           "unencodable_excluded": meta["unencodable_excluded"]}

    base = Xall.loc[[int(P[("random_forest", "N")]["id"].iloc[0])]]
    probes = {}
    for c, val in (("proto", "zz_unseen"), ("service", "zz_unseen"), ("state", "zz_unseen"), ("sbytes", np.nan), ("dur", np.inf)):
        x = base.copy()
        x[c] = x[c].astype(object) if c in ("proto", "service", "state") else x[c].astype(float)
        x.loc[x.index[0], c] = val
        probes[f"{c}={val}"] = {m: bool(d2.screenable_mask(codecs[m], x).iloc[0]) for m in d2.MODELS}
    out["probes_screenable"] = probes
    out["probe_base_screenable"] = {m: bool(d2.screenable_mask(codecs[m], base).iloc[0]) for m in d2.MODELS}

    calls = []
    d2.screen = lambda *a, **k: calls.append(1)
    old = json.loads((FAILED_RUN / "parts.json").read_text(encoding="utf-8"))
    try:
        d2.preflight_parts(old, Xall, codecs)
        out["failed_draw_preflight"] = "passed (unexpected)"
    except d2.EncodingStop as e:
        out["failed_draw_preflight"] = f"EncodingStop: {e}"
    out["rows_scored"] = len(calls)
    out["ok"] = (all(v["all_screenable"] for v in out["pools"].values()) and out["probe_base_screenable"] == {m: True for m in d2.MODELS}
                 and all(not any(v.values()) for v in probes.values()) and out["failed_draw_preflight"].startswith("EncodingStop")
                 and out["rows_scored"] == 0)
    od = ROOT / "results" / "v3_prep" / "def2_encoding_scan"
    od.mkdir(parents=True, exist_ok=True)
    (od / "unseen_smoke.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
