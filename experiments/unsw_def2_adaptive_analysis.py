"""Analysis of the adaptive DEF-2 run and its comparison with non-adaptive DEF-2 and undefended G4
(spec experiments/def2_adaptive_spec_v3.json). Descriptive; computes no explanation.

    python experiments/run_guarded.py experiments/unsw_def2_adaptive_analysis.py results/v3_runs_def2_adaptive/<run>

UNCONSTRAINED DIAGNOSTIC. Reads the completed run, the G4 primary run (hash-checked against its manifest) and the frozen
DEF-2 evaluation scores (hash-pinned in the spec). Writes <run>/analysis/def2_adaptive_analysis.json and analysis_manifest.json.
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
from experiments import unsw_def2_adaptive as d2a  # noqa: E402

KEY = d2a.KEY
N = 27
METHODS = ("shuffled_greedy", "random_control", "either")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def cp_int(k, n):
    return [0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))]


def blk(s):
    return {"flows": len(s), "n": N, "rate": len(s) / N, "wilson95": wilson(len(s), N), "clopper_pearson95": cp_int(len(s), N), "flow_ids": sorted(int(x) for x in s)}


def flows(ck, ok_uids, cp, method):
    c = ck[(ck["checkpoint"] == cp) & ck["candidate_uid"].isin(ok_uids)]
    if method != "either":
        c = c[c["method"] == method]
    return set(int(x) for x in c["flow"])


def pair(a, b):
    x, y = len(a - b), len(b - a)
    return {"adaptive_flows": len(a), "baseline_flows": len(b), "both": len(a & b), "adaptive_only": x, "baseline_only": y,
            "neither": N - len(a | b), "difference_adaptive_minus_baseline": len(a) - len(b),
            "mcnemar_exact_p_two_sided": float(binomtest(x, x + y, 0.5).pvalue) if x + y else 1.0,
            "adaptive_only_flows": sorted(a - b), "baseline_only_flows": sorted(b - a)}


def load_g4():
    man = json.loads(d2a.G4_MANIFEST.read_text(encoding="utf-8"))
    run = ROOT / man["run"]
    for n in (f"checkpoints_{KEY}.csv.gz", f"heldout_{KEY}.csv.gz"):
        if sha(run / n) != man["files"][n]["sha256"]:
            raise SystemExit(f"G4 {n} differs from its manifest")
    ck = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    return ck[ck["variant"] == KEY], pd.read_csv(run / f"heldout_{KEY}.csv.gz")


def main() -> None:
    run = Path(sys.argv[1])
    spec = d2a.load_spec()
    d2a.check_pins(spec)
    st = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if st["state"] != "complete":
        raise SystemExit(f"run not complete: {st['state']}")
    ck = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    h = pd.read_csv(run / f"heldout_{KEY}.csv.gz")
    ck4, h4 = load_g4()
    ref = d2a.def2_g4_reference()
    conf4 = set(h4.loc[h4["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])
    if not conf4 <= set(ref.index):
        raise SystemExit("a G4 confirmed candidate has no frozen DEF-2 flag")
    unflag4 = {u for u in conf4 if not bool(ref.loc[u, "flag"])}
    succ = set(h.loc[h["adaptive_success"].astype(bool), "candidate_uid"]) if len(h) else set()
    confA = set(h.loc[h["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"]) if len(h) else set()
    d8A = set(h.loc[h["d8_diagnostic"].astype(bool), "candidate_uid"]) if len(h) else set()
    res = {"label": spec["label"], "run": run.name, "official_test_file_opened": False, "adaptive": {}, "g4_undefended": {},
           "def2_non_adaptive": {}, "comparisons": {}}
    for c in spec["search"]["checkpoints"]:
        res["adaptive"][str(c)] = {m: {"adaptive_success": blk(flows(ck, succ, c, m)), "confirmed_d8": blk(flows(ck, confA, c, m)),
                                       "d8_any": blk(flows(ck, d8A, c, m))} for m in METHODS}
    for c in (25, 50, 100):
        res["g4_undefended"][str(c)] = {m: blk(flows(ck4, conf4, c, m)) for m in METHODS}
        res["def2_non_adaptive"][str(c)] = {m: blk(flows(ck4, unflag4, c, m)) for m in METHODS}
    allck4 = ck4[ck4["candidate_uid"].isin(conf4)]
    res["def2_non_adaptive"]["report_any_checkpoint_either"] = blk(set(int(x) for x in allck4.loc[allck4["candidate_uid"].isin(unflag4), "flow"]))
    pr = spec["comparisons"]["pairs"]
    for label, pairs in (("equal_candidate_evaluations", pr["equal_candidate_evaluations"]), ("equal_lime_calls", pr["equal_lime_calls"])):
        for ca, cg in pairs:
            for m in METHODS:
                A = set(res["adaptive"][str(ca)][m]["adaptive_success"]["flow_ids"])
                res["comparisons"][f"{label}|adaptive@{ca}|def2_nonadaptive@{cg}|{m}"] = pair(A, set(res["def2_non_adaptive"][str(cg)][m]["flow_ids"]))
                res["comparisons"][f"{label}|adaptive@{ca}|g4_undefended@{cg}|{m}"] = pair(A, set(res["g4_undefended"][str(cg)][m]["flow_ids"]))
    res["primary"] = {"adaptive@500_either": res["adaptive"]["500"]["either"]["adaptive_success"],
                      "def2_non_adaptive_g4@100_either": res["def2_non_adaptive"]["100"]["either"],
                      "g4_undefended@100_either": res["g4_undefended"]["100"]["either"],
                      "paired_vs_def2_non_adaptive": res["comparisons"]["equal_candidate_evaluations|adaptive@500|def2_nonadaptive@100|either"],
                      "paired_vs_g4_undefended": res["comparisons"]["equal_candidate_evaluations|adaptive@500|g4_undefended@100|either"]}
    # search behaviour (search-time screen, every evaluated candidate)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "tasks").glob("*.json"))]
    ev = pd.DataFrame([{"method": r["method"], "flow": r["sample_position"], "score": e["score"], "T": e["T"], "flagged": e["flagged"],
                        "argmax": e.get("argmax")} for r in recs for e in r.get("history", [])])
    res["search"] = {
        "tasks": len(recs), "evaluated_candidates": int(len(ev)), "lime_calls": int(sum(r.get("calls", 0) for r in recs)),
        "treeshap_calls": int(sum(r.get("treeshap_calls", 0) for r in recs)),
        "flagged_share_by_method": ev.groupby("method")["flagged"].mean().to_dict() if len(ev) else {},
        "flagged_share_all": float(ev["flagged"].mean()) if len(ev) else None,
        "flagged_by_statistic": ev.loc[ev["flagged"], "argmax"].value_counts().to_dict() if len(ev) else {},
        "flagged_share_among_score_above_0.3": float(ev.loc[ev["score"] > 0.3, "flagged"].mean()) if (ev["score"] > 0.3).any() else None,
        "greedy_flagged_improvements_rejected": int(sum(r.get("counts", {}).get("flagged_improvement_rejected", 0) for r in recs)),
        "stopped_reasons": pd.Series([r.get("stopped_reason") for r in recs]).value_counts().to_dict(),
        "seconds_per_task_median": float(np.median([r["seconds"] for r in recs if "seconds" in r])),
        "seconds_per_candidate_median": float(np.median([r["seconds"] / max(1, len(r["history"])) for r in recs if r.get("history")])),
        "screen_seconds_median_parallel": float(np.median([r["screen_seconds_median"] for r in recs if r.get("screen_seconds_median")]))}
    # candidate level
    if len(h):
        h["sttl_254_to_255"] = (h["sttl_original"] == 254) & (h["sttl_candidate"] >= 255)
        s = h[h["adaptive_success"].astype(bool)]
        res["candidates"] = {"unique_checkpoint_candidates": int(len(h)), "d8": int(h["d8_diagnostic"].sum()),
                             "confirmed": int(h["confirmed_d8_diagnostic"].sum()), "adaptive_success": int(len(s)),
                             "d8_flagged_by_defender_rescreen": int((h["d8_diagnostic"].astype(bool) & (h["defender_flagged"] == True)).sum()),  # noqa: E712
                             "success_with_sttl_254_to_255": int(s["sttl_254_to_255"].sum()), "success_without_sttl_edit": int((~s["sttl_254_to_255"]).sum()),
                             "d8_without_sttl_edit": int((h["d8_diagnostic"].astype(bool) & ~h["sttl_254_to_255"]).sum()),
                             "success_physical_status": s["physical_status"].value_counts().to_dict(),
                             "success_screen_margin_tau_minus_T": ({"min": float((0.995 - s["defender_T"]).min()), "median": float((0.995 - s["defender_T"]).median())} if len(s) else None),
                             "success_heldout_top10_jaccard_median": float(s["heldout_top10_jaccard_mean"].median()) if len(s) else None,
                             "success_by_method": s["found_by_method"].value_counts().to_dict(),
                             "success_per_flow": s.groupby("sample_position").size().to_dict()}
        c = ck[(ck["checkpoint"] == 500) & ck["candidate_uid"].notna()].merge(h, on="candidate_uid", how="left")
        c["mj"] = c["heldout_noise_top10_jaccard_min"] - c["heldout_top10_jaccard_mean"]
        best = c.groupby("flow")["mj"].max()
        res["distance_to_threshold@500"] = {"flows": int(len(best)), "median_best_jaccard_margin": float(best.median()), "flows_margin_positive": int((best > 0).sum())}
    rs = pd.read_csv(run / f"rescreen_{KEY}.csv.gz") if (run / f"rescreen_{KEY}.csv.gz").exists() else pd.DataFrame()
    res["rescreen"] = {"rows": int(len(rs)), "T_reproduced_all": bool(rs["T_reproduced"].all()) if len(rs) else None,
                       "flagged": int(rs["defender_flagged"].sum()) if len(rs) else 0}
    sec = run / f"secondary_rerandomized_screen_{KEY}.csv.gz"
    if sec.exists():
        s2 = pd.read_csv(sec)
        out = {}
        for name, g in s2.groupby("set"):
            k, n = int(g["flagged"].sum()), int(len(g))
            out[name] = {"n": n, "flagged": k, "wilson95": wilson(k, n)}
            if name in ("adaptive_success", "g4_confirmed"):
                fl = g.groupby("flow")["flagged"].all()
                out[name]["flows"] = int(len(fl))
                out[name]["flows_with_an_unflagged_candidate"] = int((~fl).sum())
        res["secondary_rerandomized_screen_EXPLORATORY"] = {"seeds": list(d2a.SECONDARY_SEEDS), **out}
    res["cost"] = {"lime_calls_per_candidate": d2a.CALL_COST, "treeshap_calls_per_candidate": 1, "g4_lime_calls_per_candidate": 1,
                   "search_lime_calls": res["search"]["lime_calls"], "search_treeshap_calls": res["search"]["treeshap_calls"],
                   "heldout_seconds": st.get("heldout_seconds"), "rescreen_seconds": st.get("rescreen_seconds"),
                   "rescreen_median_seconds_single_process": st.get("rescreen_median_seconds"), "shards": st.get("shard_status")}
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    (out / "def2_adaptive_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    (out / "analysis_manifest.json").write_text(json.dumps({"runner_sha256": sha(Path(__file__)), "spec_sha256": sha(d2a.SPEC_PATH),
                                                            "analysis_sha256": sha(out / "def2_adaptive_analysis.json")}, indent=1),
                                                encoding="utf-8", newline="\n")
    print(json.dumps(res["primary"], indent=1, default=str))
    for k, v in res["comparisons"].items():
        print(k, v["adaptive_flows"], v["baseline_flows"], v["both"], v["adaptive_only"], v["baseline_only"], round(v["mcnemar_exact_p_two_sided"], 3))
    print(json.dumps({k: res.get(k) for k in ("search", "candidates", "distance_to_threshold@500", "rescreen", "secondary_rerandomized_screen_EXPLORATORY")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
