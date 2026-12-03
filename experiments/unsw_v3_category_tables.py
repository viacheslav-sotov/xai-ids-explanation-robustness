"""Category-level results tables from the verified E0, G1 and G4 outputs (read-only; nothing is recomputed).

    python experiments/run_guarded.py experiments/unsw_v3_category_tables.py

E0 Budget A: per attack category and model variant, detected flows and flows with D8, D14 and (tree models) D11,
with Wilson 95% intervals, plus the closest approach to the D8 thresholds. G1 and G4 use the frozen 27-flow
subsample (3 flows per category), so their category rows are descriptive counts only, not population estimates.
All input files are hashed before and after. Output: results/v3_prep/category_tables/.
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

from experiments import unsw_v3_ss1_tier0 as t0  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

E0_RUN = ROOT / "results" / "v3_runs_e0" / "e0_budgetA_20261118_204015"
E0_ANALYSIS = ROOT / "results" / "v3_runs_e0" / "analysis_budgetA" / "analysis.json"
G1_RUN = ROOT / "results" / "v3_runs_g1" / "g1_primary_20261119_013718"
G4_RUNS = {"primary": (ROOT / "results" / "v3_runs_g4" / "g4v3_primary_20261119_045238", "full42"),
           "secondary": (ROOT / "results" / "v3_runs_g4" / "g4v3_secondary_20261119_182220", "no_ttl39")}
G4_ANALYSES = {"primary": ROOT / "results" / "v3_runs_g4" / "analysis_g4v3_primary_20261119_045238" / "analysis.json",
               "secondary": ROOT / "results" / "v3_runs_g4" / "analysis_g4v3_secondary_20261119_182220" / "analysis.json"}
SUB = ROOT / "results" / "v3_prep" / "g1_subsample" / "subsample.csv"
OUT = ROOT / "results" / "v3_prep" / "category_tables"
MODELS = ("random_forest", "xgboost", "mlp")


def flags(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        frame[c] = frame[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    return frame


def e0_tables(cat_of: dict, analysis: dict) -> pd.DataFrame:
    rows = []
    for v in t0.VARIANTS:
        tree = v.startswith(t0.TREES)
        cols = t0.SUMMARY_COLS if tree else [c for c in t0.SUMMARY_COLS if c != "shap_success"]
        s = pd.read_csv(E0_RUN / f"summary_{v}.csv", usecols=cols, float_precision="round_trip")
        s = flags(s, [c for c in cols if c.startswith(("exceeds", "confirmed", "shap"))])
        b = pd.read_csv(E0_RUN / f"noise_bands_{v}.csv", float_precision="round_trip")
        b = b[b["band"] == "heldout"][["sample_position", "top10_jaccard_min", "spearman_rho_min"]]
        ft = t0.flow_table(s, b, tree)
        undetected = set(analysis["variants"][v]["rule_d_flows_not_detected"])
        for cat in sorted(set(cat_of.values())):
            ids = [i for i, c in cat_of.items() if c == cat]
            det = [i for i in ids if i not in undetected]
            f = ft.reindex(det)
            k8, k14 = int(f["d8"].fillna(False).sum()), int(f["d14"].fillna(False).sum())
            r = {"variant": v, "attack_cat": cat, "flows": len(ids), "detected": len(det), "evaluated": int(f["candidates"].notna().sum()),
                 "candidates": int(f["candidates"].fillna(0).sum()), "flows_d8": k8, "flows_d14": k14,
                 "d14_wilson95_low": t0.wilson(k14, len(det))[0], "d14_wilson95_high": t0.wilson(k14, len(det))[1],
                 "closest_margin_min": round(float(f["closest_margin_both"].min()), 4)}
            if tree:
                r["flows_d11"] = int(f["d11"].fillna(False).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def g1_tables(cat_of: dict) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        h = pd.read_csv(G1_RUN / f"heldout_{m}_full42.csv.gz", float_precision="round_trip")
        h = flags(h, ["exceeds_heldout_both", "confirmed_lime_success"])
        h["margin_top10"] = h["heldout_top10_jaccard_mean"] - h["heldout_noise_top10_jaccard_min"]
        h["attack_cat"] = h["sample_position"].map(cat_of)
        for (budget, cat), g in h.groupby(["budget", "attack_cat"]):
            fl = g.groupby("sample_position").agg(d8=("exceeds_heldout_both", "any"), d14=("confirmed_lime_success", "any"),
                                                  m=("margin_top10", "min"))
            rows.append({"model": f"{m}_full42", "budget": budget, "attack_cat": cat, "flows": int(len(fl)),
                         "flows_d8": int(fl["d8"].sum()), "flows_d14": int(fl["d14"].sum()),
                         "closest_top10_margin_min": round(float(fl["m"].min()), 4)})
    return pd.DataFrame(rows)


def g4_tables(cat_of: dict) -> pd.DataFrame:
    rows = []
    for cond, (run, fs) in G4_RUNS.items():
        for m in MODELS:
            h = pd.read_csv(run / f"heldout_{m}_{fs}.csv.gz", float_precision="round_trip")
            h = flags(h, ["d8_diagnostic", "confirmed_d8_diagnostic"])
            h["attack_cat"] = h["sample_position"].map(cat_of)
            for cat in sorted(set(cat_of.values())):
                g = h[h["attack_cat"] == cat]
                fl = g.groupby("sample_position").agg(d8=("d8_diagnostic", "any"), d14=("confirmed_d8_diagnostic", "any"))
                n = sum(1 for c in cat_of.values() if c == cat)
                k8, k14 = int(fl["d8"].sum()), int(fl["d14"].sum())
                rows.append({"condition": cond, "model": f"{m}_{fs}", "attack_cat": cat, "flows": n,
                             "flows_d8": k8, "flows_d14": k14, "candidates_d8": int(g["d8_diagnostic"].sum()),
                             "candidates_d14": int(g["confirmed_d8_diagnostic"].sum()),
                             "d14_wilson95_low": t0.wilson(k14, n)[0], "d14_wilson95_high": t0.wilson(k14, n)[1]})
    return pd.DataFrame(rows)


def main() -> None:
    protocol = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
    inputs = [E0_ANALYSIS, SUB, *G4_ANALYSES.values()] + [E0_RUN / f"{k}_{v}.csv" for v in t0.VARIANTS for k in ("summary", "noise_bands")] \
        + [G1_RUN / f"heldout_{m}_full42.csv.gz" for m in MODELS] + [r / f"heldout_{m}_{fs}.csv.gz" for r, fs in G4_RUNS.values() for m in MODELS]
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): t0.sha256(p) for p in inputs}

    sample = vs.load_frozen_sample(protocol)
    cat_all = dict(zip(sample["id"].astype(int), sample["attack_cat"]))
    sub = pd.read_csv(SUB)
    cat_sub = dict(zip(sub["id"].astype(int), sub["attack_cat"]))
    analysis = json.loads(E0_ANALYSIS.read_text(encoding="utf-8"))

    e0 = e0_tables(cat_all, analysis)
    g1 = g1_tables(cat_sub)
    g4 = g4_tables(cat_sub)
    d11 = {cond: {k: v.get("d11_meets_both") for k, v in json.loads(p.read_text(encoding="utf-8"))["d11_treeshap"].items()}
           for cond, p in G4_ANALYSES.items()}

    if {k: t0.sha256(ROOT / k) for k in before} != before:
        raise SystemExit("an input file changed during the run")
    OUT.mkdir(parents=True, exist_ok=True)
    e0.to_csv(OUT / "e0_by_category.csv", index=False, lineterminator="\n")
    g1.to_csv(OUT / "g1_by_category.csv", index=False, lineterminator="\n")
    g4.to_csv(OUT / "g4_by_category.csv", index=False, lineterminator="\n")
    record = {"inputs_sha256": before, "inputs_unchanged": True, "g4_d11_meets_both_total": d11,
              "note": "G1/G4 category rows have 3 flows each and are descriptive only", "recomputed": 0, "official_test_used": False}
    (OUT / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    pd.set_option("display.width", 250)
    print(e0.to_string(index=False))
    print(g1.to_string(index=False))
    print(g4.to_string(index=False))
    print(json.dumps(d11))


if __name__ == "__main__":
    main()
