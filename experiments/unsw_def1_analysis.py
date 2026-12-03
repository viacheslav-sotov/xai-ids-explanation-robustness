"""DEF-1 analysis (spec experiments/def1_spec_v3.json, "analysis"). Descriptive; reads the DEF-1 run and the frozen G4/G2
files (hash-checked by experiments.unsw_def1.check_inputs); computes no explanation.

    python experiments/run_guarded.py experiments/unsw_def1_analysis.py results/v3_runs_def1/<run>
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import unsw_def1 as d1  # noqa: E402

N = 27
CELLS = [("G4", 100, "shuffled_greedy"), ("G4", 100, "random_control"), ("G4", 100, "either"),
         ("G2", 300, "shuffled_greedy"), ("G2", 300, "random_control"), ("G2", 300, "either"), ("G2", 100, "either")]


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def cp(k, n):
    return [0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))]


def blk(s):
    return {"flows": len(s), "n": N, "wilson95": wilson(len(s), N), "clopper_pearson95": cp(len(s), N), "flow_ids": sorted(s)}


def main() -> None:
    run = Path(sys.argv[1])
    spec = d1.load_spec()
    d1.check_inputs(spec)
    st = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if st["state"] != "complete":
        raise SystemExit(f"DEF-1 run not complete: {st['state']}")
    cand = pd.read_csv(run / "def1_candidates.csv.gz")
    long = cand.assign(uid=cand["uids"].str.split(";")).explode("uid")
    long[["set", "candidate_uid"]] = long["uid"].str.split("|", n=1, expand=True)
    sets = {}
    for name, c in spec["inputs"]["candidate_sets"].items():
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        r = ROOT / man["run"]
        h = pd.read_csv(r / c["file"])
        ck = pd.read_csv(r / f"checkpoints_{d1.KEY}.csv.gz")
        m = long[long["set"] == name].merge(h[["candidate_uid", "confirmed_d8_diagnostic", "d8_diagnostic"]], on="candidate_uid", how="left")
        if m["confirmed_d8_diagnostic"].isna().any() or len(m) != len(h):
            raise SystemExit(f"{name}: candidate mapping incomplete")
        sets[name] = (m, ck)
    res = {"label": spec["label"], "run": run.name, "cells": {}, "union_either": {}, "candidates": {}}

    def flows(name, cp_, method, col):
        m, ck = sets[name]
        ok = set(m.loc[m[col].astype(bool), "candidate_uid"])
        c = ck[(ck["checkpoint"] == cp_) & ck["candidate_uid"].isin(ok)]
        if method != "either":
            c = c[c["method"] == method]
        return set(int(x) for x in c["flow"])
    for name, cp_, method in CELLS:
        u, dfd = flows(name, cp_, method, "confirmed_d8_diagnostic"), flows(name, cp_, method, "defended_success")
        a, b = len(u - dfd), len(dfd - u)
        res["cells"][f"{name}@{cp_}|{method}"] = {"undefended": blk(u), "defended": blk(dfd), "both": len(u & dfd), "undefended_only": a,
                                                 "defended_only": b, "neither": N - len(u | dfd),
                                                 "mcnemar_exact_p_two_sided": float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0}
    u = flows("G4", 100, "either", "confirmed_d8_diagnostic") | flows("G2", 300, "either", "confirmed_d8_diagnostic")
    dfd = flows("G4", 100, "either", "defended_success") | flows("G2", 300, "either", "defended_success")
    res["union_either"] = {"undefended": blk(u), "defended": blk(dfd), "both": len(u & dfd), "undefended_only": len(u - dfd), "defended_only": len(dfd - u)}
    for name, (m, _) in sets.items():
        conf = m[m["confirmed_d8_diagnostic"].astype(bool)]
        res["candidates"][name] = {
            "candidates": int(len(m)), "single_seed_confirmed": int(len(conf)),
            "of_confirmed_defended_d8": int(conf["defended_d8"].sum()), "of_confirmed_defended_success": int(conf["defended_success"].sum()),
            "defended_success_total": int(m["defended_success"].sum()),
            "defended_success_not_single_seed_confirmed": int((m["defended_success"].astype(bool) & ~m["confirmed_d8_diagnostic"].astype(bool)).sum()),
            "defended_success_with_sttl_254_to_255": int((m["defended_success"].astype(bool) & (m["sttl_original"] == 254) & (m["sttl_candidate"] >= 255)).sum()),
            "display_confirmed": {"median_top10_jaccard": float(conf["display_top10_jaccard"].median()) if len(conf) else None,
                                  "median_spearman": float(conf["display_spearman_rho"].median()) if len(conf) else None,
                                  "share_top1_changed": float(conf["display_top1_changed"].mean()) if len(conf) else None},
            "display_all": {"median_top10_jaccard": float(m["display_top10_jaccard"].median()), "median_spearman": float(m["display_spearman_rho"].median()),
                            "share_top1_changed": float(m["display_top1_changed"].mean())}}
    # bands: single-seed held-out (frozen G4 noise bands) vs averaged B band
    man4 = json.loads((ROOT / spec["inputs"]["candidate_sets"]["G4"]["manifest"]).read_text(encoding="utf-8"))
    with gzip.open(ROOT / man4["run"] / f"noise_bands_{d1.KEY}.csv.gz", "rt") as f:
        nb = pd.read_csv(f)
    nb = nb[nb["band"] == "heldout"].set_index("sample_position")
    bd = pd.read_csv(run / "def1_bands.csv.gz").set_index("flow")
    res["bands"] = {"single_seed_median_top10_jaccard_min": float(nb.loc[bd.index, "top10_jaccard_min"].median()),
                    "single_seed_median_spearman_min": float(nb.loc[bd.index, "spearman_rho_min"].median()),
                    "averaged_B_median_top10_jaccard_min": float(bd["B_top10_jaccard_min"].median()),
                    "averaged_B_median_spearman_min": float(bd["B_spearman_rho_min"].median()),
                    "averaged_C_median_top10_jaccard_min": float(bd["C_top10_jaccard_min"].median()),
                    "averaged_C_median_spearman_min": float(bd["C_spearman_rho_min"].median())}
    fid = pd.read_csv(run / "def1_fidelity.csv.gz")
    res["fidelity_clean_originals"] = {"pairs": int(len(fid)), "median_top10_jaccard": float(fid["top10_jaccard"].median()),
                                       "median_spearman": float(fid["spearman_rho"].median()), "top1_agreement_share": float(fid["top1_agreement"].mean()),
                                       "by_seed": fid.groupby("seed")[["top10_jaccard", "spearman_rho", "top1_agreement"]].median().to_dict()}
    p1 = [s["median_seconds_per_lime"] for s in st["phase1"] if s["median_seconds_per_lime"]]
    res["cost"] = {"lime_calls_per_displayed_explanation": 5, "single_lime_calls": 1,
                   "benchmark_median_seconds_per_ED_single_process": st["benchmark_median_seconds_per_ED"],
                   "phase1_median_seconds_per_lime_5_parallel": float(np.median(p1)) if p1 else None,
                   "lime_calls_phase1": int(sum(s["new_lime_calls"] for s in st["phase1"])), "lime_calls_phase2": st["phase2_new_lime_calls"],
                   "def2_reference_seconds_per_rf_screening": 1.39}
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    (out / "def1_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    (out / "analysis_manifest.json").write_text(json.dumps({"runner_sha256": d1.sha(Path(__file__)), "spec_sha256": d1.sha(d1.SPEC_PATH),
                                                            "def1_analysis_sha256": d1.sha(out / "def1_analysis.json")}, indent=1),
                                                encoding="utf-8", newline="\n")
    print(json.dumps({k: {kk: (v[kk]["flows"] if isinstance(v[kk], dict) else v[kk]) for kk in v} for k, v in res["cells"].items()}, indent=1))
    print(json.dumps({k: res[k] for k in ("union_either", "candidates", "bands", "fidelity_clean_originals", "cost")}, indent=1, default=str))


if __name__ == "__main__":
    main()
