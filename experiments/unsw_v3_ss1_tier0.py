"""SS-1 Tier 0: sample-selection seed sensitivity of E0 Budget A, from existing E0 outputs only.

    python experiments/run_guarded.py experiments/unsw_v3_ss1_tier0.py

Draws 27-flow subsamples from the frozen 263-flow sample with seeds 2026 (must reproduce the frozen
G1/G4 subsample exactly) and 2027-2030, using the unchanged draw rule of unsw_v3_g1_subsample.draw.
For each subsample and each of the 8 E0 variants it re-reads the final E0 run (summary and noise-band
files, read-only, hashed before and after) and reports flow-level D8/D14/D11 counts with Wilson and
Clopper-Pearson intervals, plus descriptive distances to the thresholds. No explanation, model call or
search is run. Output: results/v3_prep/ss1_tier0/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_v3_g1_subsample as g1s  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

E0_RUN = ROOT / "results" / "v3_runs_e0" / "e0_budgetA_20261118_204015"
E0_ANALYSIS = ROOT / "results" / "v3_runs_e0" / "analysis_budgetA" / "analysis.json"
FROZEN_SUB = ROOT / "results" / "v3_prep" / "g1_subsample" / "subsample.csv"
OUT = ROOT / "results" / "v3_prep" / "ss1_tier0"
SEEDS = [2026, 2027, 2028, 2029, 2030]
VARIANTS = [f"{m}_{f}" for m in ("random_forest", "xgboost", "mlp", "logistic_regression") for f in ("full42", "no_ttl39")]
TREES = ("random_forest", "xgboost")
SUMMARY_COLS = ["sample_position", "heldout_top10_jaccard_mean", "heldout_spearman_mean", "exceeds_heldout_top10",
                "exceeds_heldout_spearman", "exceeds_heldout_both", "confirmed_lime_success", "shap_success", "attack_cat"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def clopper_pearson(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def check_reproduction(drawn: pd.DataFrame, frozen: pd.DataFrame) -> None:
    if list(drawn["id"]) != list(frozen["id"]):
        raise SystemExit("seed 2026 does not reproduce the frozen 27-flow subsample; stopping")


def flow_table(summary: pd.DataFrame, bands: pd.DataFrame, tree: bool) -> pd.DataFrame:
    s = summary.merge(bands, on="sample_position", how="left")
    s["margin_top10"] = s["heldout_top10_jaccard_mean"] - s["top10_jaccard_min"]
    s["margin_spearman"] = s["heldout_spearman_mean"] - s["spearman_rho_min"]
    s["margin_both"] = s[["margin_top10", "margin_spearman"]].max(axis=1)
    agg = {"candidates": ("sample_position", "size"), "d8": ("exceeds_heldout_both", "any"),
           "d14": ("confirmed_lime_success", "any"), "beyond_top10": ("exceeds_heldout_top10", "any"),
           "closest_margin_both": ("margin_both", "min")}
    if tree:
        agg["d11"] = ("shap_success", "any")
    return s.groupby("sample_position").agg(**agg)


def main() -> None:
    protocol = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
    inputs = [E0_ANALYSIS, FROZEN_SUB] + [E0_RUN / f"{k}_{v}.csv" for v in VARIANTS for k in ("summary", "noise_bands")]
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in inputs}

    sample = vs.load_frozen_sample(protocol)
    frozen = pd.read_csv(FROZEN_SUB)
    subs = {s: g1s.draw(sample, seed=s) for s in SEEDS}
    check_reproduction(subs[2026], frozen)

    analysis = json.loads(E0_ANALYSIS.read_text(encoding="utf-8"))
    rows, per_flow = [], []
    for v in VARIANTS:
        tree = v.startswith(TREES)
        cols = SUMMARY_COLS if tree else [c for c in SUMMARY_COLS if c != "shap_success"]
        summary = pd.read_csv(E0_RUN / f"summary_{v}.csv", usecols=cols, float_precision="round_trip")
        for c in ("exceeds_heldout_top10", "exceeds_heldout_spearman", "exceeds_heldout_both", "confirmed_lime_success") + (("shap_success",) if tree else ()):
            summary[c] = summary[c].astype(bool)
        bands = pd.read_csv(E0_RUN / f"noise_bands_{v}.csv", float_precision="round_trip")
        bands = bands[bands["band"] == "heldout"][["sample_position", "top10_jaccard_min", "spearman_rho_min"]]
        ft = flow_table(summary, bands, tree)
        undetected = set(analysis["variants"][v]["rule_d_flows_not_detected"])
        for seed, sub in subs.items():
            ids = list(sub["id"])
            det = [i for i in ids if i not in undetected]
            f = ft.reindex(det)
            evaluated = int(f["candidates"].notna().sum())
            k8, k14 = int(f["d8"].fillna(False).sum()), int(f["d14"].fillna(False).sum())
            row = {"seed": seed, "variant": v, "flows": len(ids), "detected": len(det), "evaluated": evaluated,
                   "flows_d8": k8, "flows_d14": k14, "d14_wilson95": wilson(k14, len(det)), "d14_clopper_pearson95": clopper_pearson(k14, len(det)),
                   "flows_beyond_top10_band": int(f["beyond_top10"].fillna(False).sum()),
                   "closest_margin_median": round(float(f["closest_margin_both"].median()), 4),
                   "closest_margin_min": round(float(f["closest_margin_both"].min()), 4),
                   "closest_margin_p10": round(float(f["closest_margin_both"].quantile(0.10)), 4)}
            if tree:
                kd = int(f["d11"].fillna(False).sum())
                row.update({"flows_d11": kd, "d11_wilson95": wilson(kd, len(det))})
            rows.append(row)
            for i in ids:
                per_flow.append({"seed": seed, "variant": v, "id": int(i), "detected": i not in undetected,
                                 "candidates": int(ft.loc[i, "candidates"]) if i in ft.index else 0,
                                 "closest_margin_both": round(float(ft.loc[i, "closest_margin_both"]), 4) if i in ft.index else None})

    ids = {s: set(sub["id"]) for s, sub in subs.items()}
    overlap = pd.DataFrame([[len(ids[a] & ids[b]) for b in SEEDS] for a in SEEDS], index=SEEDS, columns=SEEDS)
    composition = {s: sub.groupby("attack_cat")["id"].size().astype(int).to_dict() for s, sub in subs.items()}
    tcp = {s: int(sub["is_tcp"].astype(bool).sum()) for s, sub in subs.items()}

    after = {k: sha256(ROOT / k) for k in before}
    if after != before:
        raise SystemExit("an input file changed during the run")

    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tier0_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(per_flow).to_csv(OUT / "tier0_per_flow.csv", index=False, lineterminator="\n")
    overlap.to_csv(OUT / "overlap.csv", lineterminator="\n")
    record = {"rule": "unsw_v3_g1_subsample.draw(sample, seed, per_category=3); E0 final run re-read only",
              "seeds": SEEDS, "frozen_seed_2026_reproduced": True,
              "subsamples": {str(s): [int(i) for i in sub["id"]] for s, sub in subs.items()},
              "subsample_sha256": {str(s): g1s.subsample_digest(sub) for s, sub in subs.items()},
              "category_composition": {str(s): c for s, c in composition.items()}, "tcp_flows": {str(s): t for s, t in tcp.items()},
              "overlap_with_2026": {str(s): len(ids[s] & ids[2026]) for s in SEEDS},
              "e0_run": str(E0_RUN.relative_to(ROOT)).replace("\\", "/"), "input_sha256": before, "inputs_unchanged": True,
              "explanations_computed": 0, "official_test_used": False}
    (OUT / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(table.to_string(index=False))
    print(overlap.to_string())


if __name__ == "__main__":
    main()
