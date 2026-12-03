"""P3 comparison: Argus-measured synthetic flows vs the physical_v1 repair (docs/validation_protocols_v1.md, C-P3.5-6).

    python experiments/run_guarded.py experiments/unsw_p3_argus_compare.py <run dir>

Reads <run dir>/measured.csv and manifest.json (from experiments/unsw_p3_argus.py generate), checks the hash, builds
the physical_v1 prediction for every edited flow with the repository's unchanged src/unsw/physical_repair.repair()
applied to the Argus-measured base flow, and compares it with the Argus measurement of the edited flow.
Writes comparison.csv and summary.json into <run dir>. The repair formulas are not changed or fitted.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARGUS_TO_UNSW = {"SrcBytes": "sbytes", "DstBytes": "dbytes", "SrcPkts": "spkts", "DstPkts": "dpkts", "Dur": "dur",
                 "sMeanPktSz": "smean", "dMeanPktSz": "dmean", "SrcLoad": "sload", "DstLoad": "dload",
                 "SIntPkt": "sinpkt", "SrcJitter": "sjit", "sTtl": "sttl", "TcpRtt": "tcprtt", "SynAck": "synack",
                 "AckDat": "ackdat", "Rate": "rate_argus", "SAppBytes": "sappbytes"}
INTEGER = {"sbytes", "dbytes", "spkts", "dpkts", "sttl", "sappbytes"}
REPAIRED = ("sbytes", "spkts", "smean", "rate", "sload")            # edited or recomputed by physical_v1
HELD_FIXED = ("dur", "sinpkt", "sjit", "tcprtt", "synack", "ackdat", "dpkts", "dbytes", "sttl")  # unchanged by physical_v1
COMPARED = REPAIRED + HELD_FIXED


def measured_row(r: dict) -> dict:
    m = {u: float(r[a]) for a, u in ARGUS_TO_UNSW.items()}
    m["rate"] = (m["spkts"] + m["dpkts"] - 1.0) / m["dur"] if m["dur"] > 0 else 0.0   # dataset formula on measured values
    return m


def agree(feature: str, pred: float, meas: float) -> bool:
    if feature in INTEGER:
        return int(round(pred)) == int(round(meas))
    if feature == "smean":                     # the dataset's smean is an integer: compare after rounding
        return int(round(pred)) == int(round(meas))
    return abs(pred - meas) <= max(1e-6 * abs(meas), 0.5e-6)


def predict(base: dict, sbytes_target: float, spkts_target: float) -> dict:
    from src.unsw.physical_repair import repair
    cols = ["sbytes", "spkts", "dbytes", "dpkts", "dur", "smean", "dmean", "rate", "sload", "dload", "synack", "ackdat", "tcprtt"]
    orig = pd.Series({c: float(base[c]) for c in cols})
    cand = orig.copy()
    cand["sbytes"], cand["spkts"] = float(sbytes_target), float(spkts_target)
    rep = repair(orig, cand)
    pred = {c: float(rep[c]) for c in cols}
    for c in ("sinpkt", "sjit", "sttl"):
        pred[c] = float(base[c])              # physical_v1 keeps them unchanged
    return pred


def base_checks(m: dict) -> dict:
    """B0: do the repair formulas hold on the Argus-measured base flow itself?"""
    smean_r = round(m["sbytes"] / m["spkts"])
    return {"smean=round(sbytes/spkts)": int(round(m["smean"])) == smean_r,
            "rate formula = Argus Rate": abs(m["rate"] - m["rate_argus"]) <= max(1e-6 * abs(m["rate_argus"]), 0.5e-6),
            "sload=(sbytes-smean)*8/dur": agree("sload", (m["sbytes"] - smean_r) * 8 / m["dur"], m["sload"]),
            "tcprtt=synack+ackdat": agree("tcprtt", m["synack"] + m["ackdat"], m["tcprtt"])}


def main() -> None:
    run = Path(sys.argv[1])
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256((run / "measured.csv").read_bytes()).hexdigest() != man["measured_sha256"]:
        raise SystemExit("measured.csv does not match the manifest")
    rows = list(csv.DictReader(open(run / "measured.csv", encoding="utf-8")))
    base = {r["flow"]: measured_row(r) for r in rows if r["edit"] == "base"}
    out, b0 = [], defaultdict(int)
    for f, m in base.items():
        for k, v in base_checks(m).items():
            b0[k] += int(v)
    agree_n = defaultdict(lambda: defaultdict(int))
    changed = defaultdict(lambda: defaultdict(list))
    achieved = defaultdict(list)
    for r in rows:
        if r["edit"] == "base":
            continue
        b, m = base[r["flow"]], measured_row(r)
        p = predict(b, float(r["sbytes_target"]), float(r["spkts_target"]))
        achieved[r["edit"]].append({"spkts_change_pct": round(100 * (m["spkts"] / b["spkts"] - 1), 2),
                                    "sbytes_change_pct": round(100 * (m["sbytes"] / b["sbytes"] - 1), 3),
                                    "sbytes_target_pct": round(100 * (float(r["sbytes_target"]) / b["sbytes"] - 1), 3)})
        for feat in COMPARED:
            ok = agree(feat, p[feat], m[feat])
            agree_n[r["edit"]][feat] += int(ok)
            if feat in HELD_FIXED:
                diff = m[feat] - b[feat]
                if not agree(feat, b[feat], m[feat]):
                    changed[r["edit"]][feat].append(diff)
            out.append({"flow": r["flow"], "edit": r["edit"], "proto": r["proto"], "spkts_level": r["spkts"],
                        "payload": r["payload"], "timing": r["timing"], "feature": feat, "predicted": p[feat],
                        "measured": m[feat], "base": b[feat], "agree": ok,
                        "rel_diff": (m[feat] - p[feat]) / max(1.0, abs(p[feat]))})
    with open(run / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    n_per_edit = {e: sum(1 for r in rows if r["edit"] == e) for e in agree_n}
    summary = {
        "measured_sha256": man["measured_sha256"], "byte_convention": man["byte_convention"], "n_base": len(base),
        "n_edited": sum(n_per_edit.values()), "base_formula_checks_B0": {k: f"{v}/{len(base)}" for k, v in b0.items()},
        "agreement": {e: {f: f"{agree_n[e][f]}/{n_per_edit[e]}" for f in COMPARED} for e in agree_n},
        "held_fixed_changes": {e: {f: {"n_changed": len(v), "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
                                   for f, v in d.items()} for e, d in changed.items()},
        "achieved_change_ranges": {e: {k: [min(a[k] for a in v), max(a[k] for a in v)] for k in v[0]} for e, v in achieved.items()},
        "comparison_sha256": hashlib.sha256((run / "comparison.csv").read_bytes()).hexdigest(),
        "repair_module_sha256": hashlib.sha256((ROOT / "src" / "unsw" / "physical_repair.py").read_bytes()).hexdigest(),
        "unsw_records_in_comparison": False}
    (run / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
