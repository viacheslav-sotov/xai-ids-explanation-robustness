"""DEF-2-U POST-HOC DIAGNOSTIC (exploratory, written after the result; not part of the frozen spec; changes no result).

Reads only stored files (DEF-2-U task histories, G4 primary run). No new explanation, no deployed-screen call.
Question: why did no checkpoint-best candidate pass D8? Where were G4's 132 confirmed candidates in the DEF-2-U search?

    python experiments/run_guarded.py experiments/def2u_posthoc_diagnostic.py results/v3_runs_def2u/<run>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = "random_forest_full42"
G4_RUN = ROOT / "results" / "v3_runs_g4" / "g4v3_primary_20261119_045238"


def tb(s):
    return s.astype(str).str.lower() == "true"


def canon(ch):
    return json.dumps({k: float(v) for k, v in sorted(ch.items())}, sort_keys=True)


def main() -> None:
    run = Path(sys.argv[1]).resolve()
    man = json.loads((run / "search_manifest.json").read_text(encoding="utf-8"))
    sub = json.loads((run / "substitute.json").read_text(encoding="utf-8"))
    ev, flagged, rej, by_method = 0, 0, 0, {}
    hist_index = {}   # (flow, canonical changes) -> list of (T', flagged', score)
    best500 = []
    for tid in man["tasks"]:
        r = json.loads((run / "tasks" / f"{tid}.json").read_text(encoding="utf-8"))
        m = by_method.setdefault(r["method"], {"evaluated": 0, "substitute_flagged": 0, "flagged_improvements_rejected": 0, "stopped": {}})
        m["stopped"][r["stopped_reason"]] = m["stopped"].get(r["stopped_reason"], 0) + 1
        for h in r["history"]:
            ev += 1
            flagged += h["flagged"]
            m["evaluated"] += 1
            m["substitute_flagged"] += h["flagged"]
            hist_index.setdefault((r["sample_position"], canon(h["changes"])), []).append((h["T"], h["flagged"], h["score"]))
        rej += r["counts"].get("flagged_improvement_rejected", 0)
        m["flagged_improvements_rejected"] += r["counts"].get("flagged_improvement_rejected", 0)
        best500.append(r["checkpoints"]["500"]["best_score"])
    g4h = pd.read_csv(G4_RUN / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    g4c = g4h[tb(g4h["confirmed_d8_diagnostic"])]
    g4d8 = g4h[tb(g4h["d8_diagnostic"])]
    out = {"label": "POST-HOC EXPLORATORY DIAGNOSTIC; not part of the frozen DEF-2-U analysis",
           "evaluations": ev, "substitute_flagged": flagged, "substitute_flag_rate": round(flagged / ev, 4),
           "flagged_improvements_rejected": rej, "by_method": by_method, "substitute_tau": sub["tau"]}
    for name, df in (("g4_confirmed", g4c), ("g4_d8", g4d8)):
        found, fl, Ts = 0, 0, []
        sttl = {"found_flagged_254_to_255": 0, "found_flagged_other": 0}
        for _, r in df.iterrows():
            k = (int(r["sample_position"]), canon(json.loads(r["changes_json"])))
            if k in hist_index:
                found += 1
                T, f, _ = hist_index[k][0]
                fl += f
                Ts.append(T)
                ch = json.loads(r["changes_json"])
                if f:
                    sttl["found_flagged_254_to_255" if float(ch.get("sttl", -1)) == 255.0 else "found_flagged_other"] += 1
        out[name] = {"candidates": int(len(df)), "flows": int(df["sample_position"].nunique()), "evaluated_in_def2u_search": found,
                     "substitute_flagged_when_evaluated": fl, "substitute_T_quartiles": [float(x) for x in np.quantile(Ts, [0, 0.25, 0.5, 0.75, 1])] if Ts else None,
                     **sttl}
    ck4 = pd.read_csv(G4_RUN / f"checkpoints_{KEY}.csv.gz")
    ck4 = ck4[(ck4["variant"] == KEY) & (ck4["checkpoint"] == 100)]
    out["checkpoint_best_objective"] = {"def2u_at_500_median": float(np.median(best500)), "def2u_at_500_mean": float(np.mean(best500)),
                                        "g4_at_100_median": float(ck4["best_score"].median()), "g4_at_100_mean": float(ck4["best_score"].mean())}
    (run / "posthoc_diagnostic.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
