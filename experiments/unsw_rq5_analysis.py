"""RQ5 / H4: matched LIME-TreeSHAP analysis on the E0 Budget A candidates (descriptive).

    python experiments/run_guarded.py experiments/unsw_rq5_analysis.py

Implements docs/rq5_analysis_spec.md (frozen Nov 23, 2026) for protocol v3 keys rq5 and statistics.tests.rq5
(decision D-v3-7). Reads only the frozen E0 outputs (hash-checked against the E0 file manifest); computes no
explanation, refits nothing and never reads the official test partition.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E0_RUN = ROOT / "results" / "v3_runs_e0" / "e0_budgetA_20261118_204015"
E0_MANIFEST = ROOT / "results" / "v3_runs_e0" / "analysis_budgetA" / "run_file_manifest.json"
SPEC = ROOT / "docs" / "rq5_analysis_spec.md"
OUT_ROOT = ROOT / "results" / "v3_runs_rq5"
VARIANTS = ("random_forest_full42", "xgboost_full42", "random_forest_no_ttl39", "xgboost_no_ttl39")
N_BOOT, SEED, MIN_STRATUM = 10_000, 2026, 10
# metric -> (LIME column, TreeSHAP column); difference = LIME - TreeSHAP
METRICS = {
    "top10_jaccard": ("rq5_lime_top10_jaccard", "rq5_shap_top10_jaccard"),
    "spearman_rho": ("rq5_lime_spearman_rho", "rq5_shap_spearman_rho"),
    "spearman_abs_tieaware": ("rq5_lime_spearman_abs_tieaware", "rq5_shap_spearman_abs_tieaware"),
    "top1_changed": ("rq5_lime_top1_changed", "rq5_shap_top1_changed"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_inputs() -> dict[str, str]:
    man = json.loads(E0_MANIFEST.read_text(encoding="utf-8-sig"))[E0_RUN.name]
    out = {}
    for v in VARIANTS:
        for name in (f"summary_{v}.csv", f"noise_bands_{v}.csv"):
            h = sha256_file(E0_RUN / name)
            if h != man[name]["sha256"]:
                raise SystemExit(f"{name} does not match the E0 manifest")
            out[name] = h
    return out


def flow_table(summ: pd.DataFrame, reliable_only: bool, agg: str) -> pd.DataFrame:
    s = summ[summ["shap_pair_reliable"].astype(bool)] if reliable_only else summ
    rows = {}
    for m, (lc, sc) in METRICS.items():
        d = s[[lc, sc]].astype(float).copy()
        d["diff"] = d[lc] - d[sc]
        d["flow"] = s["sample_position"].to_numpy()
        g = d.groupby("flow")
        rows[f"lime_{m}"] = g[lc].agg(agg)          # pandas mean/median skip NaN
        rows[f"shap_{m}"] = g[sc].agg(agg)
        rows[f"diff_{m}"] = g["diff"].agg(agg)
    ft = pd.DataFrame(rows)
    ft["n_candidates"] = s.groupby("sample_position").size()
    meta = s.groupby("sample_position")[["attack_cat", "is_tcp", "tier"]].first()
    return ft.join(meta).sort_index()


def summarize(ft: pd.DataFrame, with_ci: bool = True) -> dict:
    n = len(ft)
    res = {"n_flows": int(n)}
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n)) if (with_ci and n) else None
    for m in METRICS:
        r = {}
        for part in ("lime", "shap", "diff"):
            x = ft[f"{part}_{m}"].to_numpy(dtype=float)
            ok = ~np.isnan(x)
            r[f"{part}_median"] = float(np.median(x[ok])) if ok.any() else None
            if idx is not None:
                bs = np.nanmedian(x[idx], axis=1)
                r[f"{part}_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        x = ft[f"diff_{m}"].to_numpy(dtype=float)
        x = x[~np.isnan(x)]
        r["diff_mean"] = float(x.mean()) if len(x) else None
        r["flows_diff_pos"] = int((x > 1e-12).sum())
        r["flows_diff_neg"] = int((x < -1e-12).sum())
        r["flows_diff_zero"] = int((np.abs(x) <= 1e-12).sum())
        r["flows_nan"] = int(n - len(x))
        res[m] = r
    return res


def main() -> None:
    hashes = verify_inputs()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"rq5_{stamp}"
    out_dir.mkdir(parents=True)
    results = {"label": "RQ5/H4 matched LIME-TreeSHAP analysis; descriptive; protocol v3 D-v3-7; docs/rq5_analysis_spec.md",
               "e0_run": E0_RUN.name, "official_test_file_opened": False, "n_boot": N_BOOT, "seed": SEED, "variants": {}}
    for v in VARIANTS:
        summ = pd.read_csv(E0_RUN / f"summary_{v}.csv")
        summ = summ[summ["rq5_n_features"].notna()].copy()
        nz_o = summ["rq5_n_features"] - summ["rq5_shap_exact_zero_features_orig"]
        nz_c = summ["rq5_n_features"] - summ["rq5_shap_exact_zero_features_cand"]
        unrel = summ[~summ["shap_pair_reliable"].astype(bool)]
        info = {"candidates": int(len(summ)), "flows": int(summ["sample_position"].nunique()),
                "unreliable_pairs": int(len(unrel)), "flows_with_unreliable_pairs": int(unrel["sample_position"].nunique()),
                "flows_all_pairs_unreliable": int((summ.groupby("sample_position")["shap_pair_reliable"].apply(lambda s: (~s.astype(bool)).all())).sum()),
                "candidates_shap_lt10_nonzero": int(((nz_o < 10) | (nz_c < 10)).sum()),
                "tieaware_nan_lime": int(summ["rq5_lime_spearman_abs_tieaware"].isna().sum()),
                "tieaware_nan_shap": int(summ["rq5_shap_spearman_abs_tieaware"].isna().sum())}
        prim = flow_table(summ, reliable_only=True, agg="mean")
        prim.to_csv(out_dir / f"flow_level_{v}.csv", lineterminator="\n")
        block = {"inputs": info, "primary": summarize(prim),
                 "sensitivity_within_flow_median": summarize(flow_table(summ, True, "median")),
                 "sensitivity_all_pairs": summarize(flow_table(summ, False, "mean")), "strata": {}}
        for col in ("attack_cat", "is_tcp", "tier"):
            block["strata"][col] = {}
            for val, g in prim.groupby(col):
                block["strata"][col][str(val)] = summarize(g, with_ci=len(g) >= MIN_STRATUM)
        nb = pd.read_csv(E0_RUN / f"noise_bands_{v}.csv")
        nb = nb[(nb["band"] == "heldout") & nb["sample_position"].isin(prim.index)]
        block["context_lime_seed_noise_exploratory"] = {
            "n_flows": int(len(nb)),
            "median_seed_pair_top10_jaccard_mean": float(nb["top10_jaccard_mean"].median()),
            "median_seed_pair_spearman_rho_mean": float(nb["spearman_rho_mean"].median()),
            "note": "LIME's seed-to-seed similarity on the unmodified original (6 held-out seed pairs); TreeSHAP has no seed noise; context only, not a threshold"}
        results["variants"][v] = block
    (out_dir / "rq5_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
    files = {p.name: sha256_file(p) for p in sorted(out_dir.iterdir())}
    manifest = {"created_utc": stamp, "runner_sha256": sha256_file(Path(__file__)), "spec_sha256": sha256_file(SPEC),
                "inputs_sha256": hashes, "outputs_sha256": files, "official_test_file_opened": False}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    print(out_dir)
    for v, b in results["variants"].items():
        p = b["primary"]
        print(v, b["inputs"], {m: (round(p[m]["lime_median"], 4), round(p[m]["shap_median"], 4), round(p[m]["diff_median"], 4), [round(x, 4) for x in p[m]["diff_ci95"]]) for m in METRICS})


if __name__ == "__main__":
    main()
