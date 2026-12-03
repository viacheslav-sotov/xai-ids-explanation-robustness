"""Analysis of the G2 multi-seed attacker run and its comparison with G4 (spec experiments/step6_g2_spec_v3.json).

    python experiments/run_guarded.py experiments/unsw_v3_g2_analysis.py results/v3_runs_g2/<run>

UNCONSTRAINED DIAGNOSTIC. Reads the completed G2 run and the G4 primary run (read only, hash-checked against its file
manifest); computes no explanation. Writes <run>/analysis/g2_analysis.json and analysis_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import unsw_step6_g4 as g4  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402

SPEC = ROOT / "experiments" / "step6_g2_spec_v3.json"
G4_MANIFEST = ROOT / "results" / "v3_runs_g4" / "g4_primary_file_manifest.json"
KEY = "random_forest_full42"
N_FLOWS = 27


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [None, None]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def clopper(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def load_g4() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    man = json.loads(G4_MANIFEST.read_text(encoding="utf-8"))
    run = ROOT / man["run"] if not Path(man["run"]).is_absolute() else Path(man["run"])
    files = man["files"]
    for name in (f"checkpoints_{KEY}.csv.gz", f"heldout_{KEY}.csv.gz"):
        ent = files[name] if name in files else files[f"{run.name}/{name}"] if f"{run.name}/{name}" in files else None
        if ent is None:
            raise SystemExit(f"{name} not in the G4 file manifest")
        h = ent["sha256"] if isinstance(ent, dict) else ent
        if sha(run / name) != h:
            raise SystemExit(f"G4 {name} differs from its manifest")
    return pd.read_csv(run / f"checkpoints_{KEY}.csv.gz"), pd.read_csv(run / f"heldout_{KEY}.csv.gz"), run.name


def flow_success(ck: pd.DataFrame, confirmed: set, d8: set, checkpoint: int) -> dict[str, dict[str, set]]:
    c = ck[ck["checkpoint"] == checkpoint]
    out = {}
    for method in ("shuffled_greedy", "random_control", "either"):
        m = c if method == "either" else c[c["method"] == method]
        out[method] = {"confirmed": set(m.loc[m["candidate_uid"].isin(confirmed), "flow"].astype(int)),
                       "d8": set(m.loc[m["candidate_uid"].isin(d8), "flow"].astype(int))}
    return out


def block(s: set) -> dict:
    k = len(s)
    return {"flows": k, "n": N_FLOWS, "rate": k / N_FLOWS, "wilson95": wilson(k, N_FLOWS), "clopper_pearson95": clopper(k, N_FLOWS),
            "flow_ids": sorted(int(x) for x in s)}


def sttl_flags(held: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
    out = []
    for _, r in held.iterrows():
        o = X.loc[int(r["sample_position"])]
        c = g4.apply_changes(o.copy(), json.loads(r["changes_json"]))
        out.append(bool(float(o["sttl"]) == 254.0 and float(c["sttl"]) >= 255.0))
    return pd.Series(out, index=held.index)


def main() -> None:
    run = Path(sys.argv[1])
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise SystemExit(f"G2 run not complete: {status['state']}")
    ck2 = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    h2 = pd.read_csv(run / f"heldout_{KEY}.csv.gz")
    ck4, h4, g4_run = load_g4()
    X = vd.load_official_train().set_index("id").loc[sorted(set(ck2["flow"]) | set(ck4["flow"])), vd.feature_order()]
    conf2, d82 = set(h2.loc[h2["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"]), set(h2.loc[h2["d8_diagnostic"].astype(bool), "candidate_uid"])
    conf4, d84 = set(h4.loc[h4["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"]), set(h4.loc[h4["d8_diagnostic"].astype(bool), "candidate_uid"])
    res = {"label": spec["label"], "g2_run": run.name, "g4_run": g4_run, "official_test_file_opened": False,
           "g2": {}, "g4": {}, "comparisons": {}}
    for cp in spec["run"]["checkpoints"]:
        fs = flow_success(ck2, conf2, d82, cp)
        res["g2"][str(cp)] = {m: {"confirmed": block(v["confirmed"]), "d8_any": block(v["d8"])} for m, v in fs.items()}
    for cp in (25, 50, 100):
        fs = flow_success(ck4, conf4, d84, cp)
        res["g4"][str(cp)] = {m: {"confirmed": block(v["confirmed"]), "d8_any": block(v["d8"])} for m, v in fs.items()}
    for label, pairs in spec["comparison_with_g4"]["pairs"].items():
        for c2, c4 in pairs:
            for m in ("shuffled_greedy", "random_control", "either"):
                a = set(res["g2"][str(c2)][m]["confirmed"]["flow_ids"])
                b = set(res["g4"][str(c4)][m]["confirmed"]["flow_ids"])
                g2_only, g4_only = len(a - b), len(b - a)
                disc = g2_only + g4_only
                res["comparisons"][f"{label}|g2@{c2}|g4@{c4}|{m}"] = {
                    "g2_flows": len(a), "g4_flows": len(b), "both": len(a & b), "g2_only": g2_only, "g4_only": g4_only,
                    "neither": N_FLOWS - len(a | b), "difference_g2_minus_g4": len(a) - len(b),
                    "mcnemar_exact_p_two_sided": (float(binomtest(g2_only, disc, 0.5).pvalue) if disc else 1.0),
                    "g2_only_flows": sorted(a - b), "g4_only_flows": sorted(b - a)}
    # candidate level (descriptive)
    h2["sttl_254_to_255"] = sttl_flags(h2, X)
    h4["sttl_254_to_255"] = sttl_flags(h4, X)

    def cand(h):
        c = h[h["confirmed_d8_diagnostic"].astype(bool)]
        d = h[h["d8_diagnostic"].astype(bool)]
        return {"unique_candidates": int(len(h)), "d8_candidates": int(len(d)), "confirmed_candidates": int(len(c)),
                "d8_rate_per_candidate": float(len(d) / len(h)) if len(h) else None,
                "d8_with_sttl_254_to_255": int(d["sttl_254_to_255"].sum()), "d8_without_sttl_edit": int((~d["sttl_254_to_255"]).sum()),
                "candidates_without_sttl_edit_meeting_d8": int((~h["sttl_254_to_255"] & h["d8_diagnostic"].astype(bool)).sum()),
                "candidates_without_sttl_edit": int((~h["sttl_254_to_255"]).sum()),
                "confirmed_physical_status": c["physical_status"].value_counts().to_dict(),
                "all_physical_status": h["physical_status"].value_counts().to_dict(),
                "heldout_top10_jaccard_mean_of_confirmed": (float(c["heldout_top10_jaccard_mean"].median()) if len(c) else None)}
    res["candidates"] = {"g2": cand(h2), "g4": cand(h4)}
    # distance to threshold per flow at the final checkpoints (descriptive): best margin over the flow's checkpoint-best candidates
    def margins(ck, h, cp):
        c = ck[(ck["checkpoint"] == cp) & ck["candidate_uid"].notna()].merge(h, on="candidate_uid", how="left")
        c["mj"] = c["heldout_noise_top10_jaccard_min"] - c["heldout_top10_jaccard_mean"]
        best = c.groupby("flow")["mj"].max()
        return {"flows": int(len(best)), "median_best_jaccard_margin": float(best.median()), "flows_margin_positive": int((best > 0).sum())}
    res["distance_to_threshold"] = {"g2@300": margins(ck2, h2, 300), "g2@100": margins(ck2, h2, 100), "g4@100": margins(ck4, h4, 100)}
    # search behaviour
    res["search"] = {"g2_stopped_reasons": ck2.drop_duplicates("task_id")["stopped_reason"].value_counts().to_dict(),
                     "g2_calls_used": ck2.drop_duplicates("task_id")["calls_used"].describe().to_dict(),
                     "g4_stopped_reasons": ck4.drop_duplicates("task_id")["stopped_reason"].value_counts().to_dict()}
    res["objective_reproduction"] = {"g2_not_reproduced": int((~h2["objective_reproduced"].astype(bool)).sum()),
                                     "g2_max_gap": float((h2["objective_recomputed"] - h2["multi_seed_objective"]).abs().max())}
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    (out / "g2_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    (out / "analysis_manifest.json").write_text(json.dumps({"runner_sha256": sha(Path(__file__)), "spec_sha256": sha(SPEC),
                                                            "g2_analysis_sha256": sha(out / "g2_analysis.json")}, indent=1),
                                                encoding="utf-8", newline="\n")
    p = res["comparisons"]
    print(json.dumps({k: {kk: v[kk] for kk in ("g2_flows", "g4_flows", "both", "g2_only", "g4_only", "mcnemar_exact_p_two_sided")}
                      for k, v in p.items()}, indent=1))
    print(json.dumps(res["candidates"], indent=1, default=str))


if __name__ == "__main__":
    main()
