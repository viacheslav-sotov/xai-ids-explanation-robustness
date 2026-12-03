"""G4 full42 (primary) vs no_ttl39 (secondary, amendment G4-S1) on the same 27 flows. Descriptive only; read-only. Run under
the guard after both runs and the per-run analysis (experiments/unsw_v3_g4_analysis.py) exist:

    python experiments/run_guarded.py experiments/unsw_v3_g4_secondary_compare.py <primary run dir> <secondary run dir> [<output json>]

The two conditions are distinct model conditions with different search spaces (35 vs 32 editable features, different RNG
trajectories); nothing is pooled and no test is applied. Reports, per model: flow-level D8 / D14 counts with Wilson and
Clopper-Pearson intervals per method and checkpoint in each condition; the paired per-flow 2x2 table (success in full42 vs
no_ttl39); per-flow closest approach to the two thresholds in each condition; query spending and objective; TreeSHAP D11;
and the features edited by the D8 and near-D8 candidates of the secondary run (the 20 candidates closest to both thresholds).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_v3_g4_analysis as an  # noqa: E402

MODELS = ("random_forest", "xgboost", "mlp")
NEAR = 20


def flow_success(x: pd.DataFrame, cp: int, method: str | None, col: str) -> pd.Series:
    g = x[x["checkpoint"] == cp]
    if method:
        g = g[g["method"] == method]
    return g.groupby("flow")[col].any()


def main() -> None:
    prim, sec = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else sec.parent / f"analysis_{sec.name}" / "full42_vs_no_ttl39.json"
    runs = {"full42": an.load_run(prim), "no_ttl39": an.load_run(sec)}
    tasks = {"full42": an.load_tasks(prim), "no_ttl39": an.load_tasks(sec)}
    res: dict = {"primary_run": prim.as_posix(), "secondary_run": sec.as_posix(),
                 "note": "distinct model conditions and search spaces (amendment G4-S1: 35 vs 32 editable features); descriptive only; "
                         "a no_ttl39 null result supports but does not prove a TTL-dependent mechanism (retrained models, different LIME "
                         "feature spaces)", "models": {}}
    for m in MODELS:
        block: dict = {}
        xs = {}
        for cond in ("full42", "no_ttl39"):
            v = f"{m}_{cond}"
            if v not in runs[cond]:
                continue
            d = runs[cond][v]
            t = tasks[cond][tasks[cond]["model_key"] == v]
            n = int(t[t["rule_d"].isna()]["sample_position"].nunique())
            x = an.run_level(d["checkpoints"], d["heldout"])
            xs[cond] = x
            h = d["heldout"]
            cells = []
            for cp in an.CHECKPOINTS:
                for meth in ("shuffled_greedy", "random_control", None):
                    s14, s8 = flow_success(x, cp, meth, "confirmed_d8_diagnostic"), flow_success(x, cp, meth, "d8_diagnostic")
                    k, k8 = int(s14.sum()), int(s8.sum())
                    cells.append({"checkpoint": cp, "method": meth or "either_method (descriptive)", "flows": n, "flows_d8": k8, "flows_d8_d14": k,
                                  "wilson95": [an.r(z) for z in an.wilson(k, n)], "clopper_pearson95": [an.r(z) for z in an.clopper_pearson(k, n)]})
            g = t[t["rule_d"].isna()]
            spend = {meth: {"runs": int(len(gg)), "calls_mean": an.r(gg["calls"].mean(), 2), "calls_min": int(gg["calls"].min()),
                            "stopped": gg["stopped_reason"].value_counts().to_dict(), "benign_rejections": int(gg.get("n_benign", pd.Series(dtype=float)).sum()),
                            "best_mean_100": an.r(gg["best_100"].mean()), "best_max_100": an.r(gg["best_100"].max())}
                     for meth, gg in g.groupby("method")}
            th = an.thresholds(h)
            block[cond] = {"detected_flows": n, "unique_candidates": int(len(h)), "d8_candidates": int(h["d8_diagnostic"].sum()),
                           "d8_d14_candidates": int(h["confirmed_d8_diagnostic"].sum()), "p1": cells, "spending": spend,
                           "beyond_top10_band": th["beyond_top10_band"], "beyond_spearman_band": th["beyond_spearman_band"],
                           "beyond_both": th["beyond_both"], "closest_candidate": th["closest_candidate"],
                           "d11": an.d11(h) if m in ("random_forest", "xgboost") else None}
            if cond == "no_ttl39":
                near = h.nsmallest(NEAR, "margin_both")
                block[cond]["near_candidates"] = {"n": int(len(near)), "margin_both_max": an.r(near["margin_both"].max()),
                                                  "feature_counts": dict(Counter(f for s_ in near["changed_features"].fillna("") for f in s_.split(";") if f).most_common()),
                                                  "flows": near["sample_position"].value_counts().to_dict()}
                dd = h[h["d8_diagnostic"]]
                block[cond]["d8_feature_counts"] = dict(Counter(f for s_ in dd["changed_features"].fillna("") for f in s_.split(";") if f).most_common())
        if set(xs) == {"full42", "no_ttl39"}:
            pair = {}
            for cp in an.CHECKPOINTS:
                for col in ("confirmed_d8_diagnostic", "d8_diagnostic"):
                    a, b = flow_success(xs["full42"], cp, None, col), flow_success(xs["no_ttl39"], cp, None, col)
                    fl = sorted(set(a.index) | set(b.index))
                    a, b = a.reindex(fl, fill_value=False), b.reindex(fl, fill_value=False)
                    pair[f"{col}@{cp}"] = {"both": int((a & b).sum()), "only_full42": int((a & ~b).sum()), "only_no_ttl39": int((~a & b).sum()),
                                           "neither": int((~a & ~b).sum()), "rate_difference_no_ttl39_minus_full42": an.r((b.sum() - a.sum()) / len(fl))}
            pf = []
            for cond in ("full42", "no_ttl39"):
                h = runs[cond][f"{m}_{cond}"]["heldout"]
                pf.append(h.groupby("sample_position")["margin_both"].min().rename(f"closest_margin_{cond}"))
            per_flow = pd.concat(pf, axis=1)
            per_flow["difference"] = per_flow["closest_margin_no_ttl39"] - per_flow["closest_margin_full42"]
            block["paired_flows"] = pair
            block["per_flow_closest_margin"] = per_flow.round(4).reset_index().to_dict("records")
        res["models"][m] = block
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
    for m, b in res["models"].items():
        print(m, json.dumps({c: {k: b[c][k] for k in ("unique_candidates", "d8_candidates", "d8_d14_candidates", "beyond_both")} for c in ("full42", "no_ttl39") if c in b}))
        if "paired_flows" in b:
            print("  paired", json.dumps(b["paired_flows"]))
    print(f"written {out}")


if __name__ == "__main__":
    main()
