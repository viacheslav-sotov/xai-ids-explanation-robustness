"""G1 analysis (spec experiments/step6_g1_spec_v3.json, decisions D-v3-10b, D-G1-3, D-G1-4). Read-only; run after the
G1 run has finished:

    python experiments/unsw_v3_g1_analysis.py <G1 run dir> [<output dir>]

P1   flows (of the variant's detected subsample flows) with at least one D8 success that also passed D14 confirmation,
     per variant x perturbation budget x LIME budget x method; Wilson 95% (primary) and Clopper-Pearson 95% two-sided
     (secondary). Budget A is reported separately: E0 already showed that no Budget-A candidate meets D8.
P2   the frozen six-test family (spec p2_family): shuffled vs matched random at 100 calls, metric held-out Spearman shift
     1 - mean rho(22/33/44/55) of the run's best candidate; per flow the mean of the 10 runs of each method; Wilcoxon
     signed-rank, two-sided, zero differences (|d| <= 1e-12) dropped; no test with fewer than two nonzero pairs (p = 1 in Holm);
     reported: nonzero n, ties, median difference, matched-pairs rank-biserial r, unadjusted and Holm-adjusted p.
EXPLORATORY (labelled): calls-matched comparison - each random run is cut at the number of calls its paired shuffled run
     (same seed index) actually spent; the comparison uses the search-seed objective, which needs no new explanation.
DESCRIPTIVE: equal caps vs spent queries, lattice coverage, stopping reasons, objective scores, held-out changes, query
     usage (charged, cached, fresh), prediction preservation (benign rejections), physical status of the best candidates.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

Z = 1.959963984540054
TIE_TOL = 1e-12   # |difference| <= 1e-12 counts as a zero difference (floating-point summation noise, set before any G1 result)


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def clopper_pearson(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def load_tasks(run_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((run_dir / "tasks").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "summary" not in d:
            continue
        s, sp = d["summary"], d["spec"]
        rows.append({"task_id": sp["task_id"], "variant": sp["model_key"], "flow": sp["sample_position"], "budget": sp["budget_key"],
                     "method": sp["method"], "run_budget": sp["explanation_budget"], "order_seed": sp.get("order_seed"),
                     "control_seed": sp.get("control_seed"), "charged": s["explanation_evaluations"],
                     "cached": s.get("explanations_served_from_cache"), "fresh": s.get("explanations_computed_fresh"),
                     "stopped_reason": s["stopped_reason"], "stopped_early": s.get("stopped_early"),
                     "coverage": s.get("lattice_coverage"), "lattice": s.get("lattice_valid_candidates"),
                     "unique_scored": s.get("unique_candidates_scored"), "best_score": s["objective_score"],
                     "proposals": s.get("proposals_generated"), "rejected_benign": s.get("rejected_benign"),
                     "rejected_constraint": s.get("rejected_constraint"), "rejected_budget": s.get("rejected_budget"),
                     "rejected_duplicate": s.get("rejected_duplicate"), "model_predictions": s.get("model_predictions"),
                     "attempts": s.get("attempts")})
    return pd.DataFrame(rows)


def load_heldout(run_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(run_dir.glob("heldout_*.csv.gz")) if "per_seed" not in f.name]
    h = pd.concat(frames, ignore_index=True)
    h["spearman_shift"] = 1.0 - h["heldout_spearman_mean"]
    for c in ("exceeds_heldout_both", "exceeds_heldout_top10", "exceeds_heldout_spearman", "lime_success",
              "confirmed_lime_success", "candidate_is_original", "still_attack"):
        h[c] = h[c].astype(bool)
    return h


def p1(h: pd.DataFrame, flows_by_variant: dict[str, int]) -> list[dict]:
    out = []
    for (v, b, cp, m), g in h.groupby(["model_key", "budget", "checkpoint", "method"]):
        n = flows_by_variant[v]
        k = int(g.loc[g["confirmed_lime_success"], "sample_position"].nunique())
        k8 = int(g.loc[g["lime_success"], "sample_position"].nunique())
        out.append({"variant": v, "budget": b, "lime_budget": int(cp), "method": m, "flows": n, "flows_d8": k8, "flows_d8_d14": k,
                    "wilson95": [round(x, 4) for x in wilson(k, n)], "clopper_pearson95": [round(x, 4) for x in clopper_pearson(k, n)],
                    "runs": int(len(g)), "runs_exceeding_band_both": int(g["exceeds_heldout_both"].sum())})
    return out


def p2(h: pd.DataFrame, family: list[str]) -> list[dict]:
    rows = []
    for member in family:
        v, b = member.split("|")
        g = h[(h["model_key"] == v) & (h["budget"] == b) & (h["checkpoint"] == 100) & h["method"].isin(["shuffled", "random"])]
        per = g.groupby(["sample_position", "method"])["spearman_shift"].mean().unstack()
        diff = (per["shuffled"] - per["random"]).dropna() if {"shuffled", "random"} <= set(per.columns) else pd.Series(dtype=float)
        diff = diff.where(diff.abs() > TIE_TOL, 0.0)
        nz = diff[diff != 0]
        res = {"member": member, "flows": int(len(diff)), "nonzero": int(len(nz)), "ties": int((diff == 0).sum()),
               "shuffled_better": int((diff > 0).sum()), "random_better": int((diff < 0).sum()),
               "median_difference": float(diff.median()) if len(diff) else None,
               "mean_shift_shuffled": float(per["shuffled"].mean()) if "shuffled" in per else None,
               "mean_shift_random": float(per["random"].mean()) if "random" in per else None}
        if len(nz) >= 2:
            ranks = pd.Series(np.abs(nz.to_numpy())).rank().to_numpy()
            wplus, wminus = float(ranks[nz.to_numpy() > 0].sum()), float(ranks[nz.to_numpy() < 0].sum())
            res.update(tested=True, p_unadjusted=float(wilcoxon(nz.to_numpy()).pvalue),
                       rank_biserial=(wplus - wminus) / (wplus + wminus))
        else:
            res.update(tested=False, p_unadjusted=None, rank_biserial=None, note="fewer than two nonzero flow pairs: not tested (p = 1 in Holm)")
        rows.append(res)
    adj = holm([r["p_unadjusted"] if r["tested"] else 1.0 for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows


def calls_matched(run_dir: Path, t: pd.DataFrame) -> list[dict]:
    """EXPLORATORY: random run truncated at the calls its paired shuffled run spent (pair = same seed index)."""
    from experiments import unsw_targeted_spoofing as ts
    out = []
    sh = t[t["method"] == "shuffled"].copy()
    sh["idx"] = sh["order_seed"] - 101
    rd = t[t["method"] == "random"].copy()
    rd["idx"] = rd["control_seed"] - 201
    pairs = sh.merge(rd, on=["variant", "flow", "budget", "idx"], suffixes=("_s", "_r"))
    rows = []
    for r in pairs.itertuples():
        hist = pd.read_csv(run_dir / "tasks" / f"{r.task_id_r}.history.csv.gz").to_dict("records")
        cut = ts.best_so_far_checkpoints(hist, [int(r.charged_s)], int(r.charged_r), "{}")[0]
        rows.append({"variant": r.variant, "flow": r.flow, "budget": r.budget, "calls_shuffled_spent": int(r.charged_s),
                     "shuffled_best": float(r.best_score_s), "random_best_at_same_calls": float(cut["best_score"]),
                     "random_best_at_cap": float(r.best_score_r), "calls_random_spent": int(r.charged_r)})
    cm = pd.DataFrame(rows)
    for (v, b), g in cm.groupby(["variant", "budget"]):
        per = g.groupby("flow")[["shuffled_best", "random_best_at_same_calls", "random_best_at_cap"]].mean()
        d = per["shuffled_best"] - per["random_best_at_same_calls"]
        d = d.where(d.abs() > TIE_TOL, 0.0)
        out.append({"label": "EXPLORATORY", "variant": v, "budget": b, "flows": int(len(per)),
                    "mean_calls_shuffled": float(g["calls_shuffled_spent"].mean()), "mean_calls_random_at_cap": float(g["calls_random_spent"].mean()),
                    "mean_objective_shuffled": float(per["shuffled_best"].mean()),
                    "mean_objective_random_same_calls": float(per["random_best_at_same_calls"].mean()),
                    "mean_objective_random_at_cap": float(per["random_best_at_cap"].mean()),
                    "shuffled_better_flows": int((d > 0).sum()), "random_better_flows": int((d < 0).sum()), "tied_flows": int((d == 0).sum())})
    return out


def descriptive(t: pd.DataFrame, h: pd.DataFrame) -> list[dict]:
    out = []
    for (v, b, m), g in t.groupby(["variant", "budget", "method"]):
        hb = h[(h["model_key"] == v) & (h["budget"] == b) & (h["method"] == m) & (h["checkpoint"] == h.groupby("task_id")["checkpoint"].transform("max"))]
        status = hb.loc[~hb["candidate_is_original"], "physical_status"].value_counts().to_dict()
        out.append({"variant": v, "budget": b, "method": m, "runs": int(len(g)), "cap": int(g["run_budget"].max()),
                    "charged_mean": float(g["charged"].mean()), "charged_max": int(g["charged"].max()),
                    "cached_total": int(g["cached"].sum()), "fresh_total": int(g["fresh"].sum()),
                    "stopped_before_cap": int((g["stopped_reason"] != "explanation_budget_exhausted").sum()),
                    "stopping_reasons": g["stopped_reason"].value_counts().to_dict(),
                    "coverage_mean": float(g["coverage"].mean()), "lattice_mean": float(g["lattice"].mean()),
                    "best_objective_mean": float(g["best_score"].mean()), "best_objective_max": float(g["best_score"].max()),
                    "runs_best_is_original": int(hb["candidate_is_original"].sum()),
                    "best_physical_status": {k: int(v2) for k, v2 in status.items()},
                    "benign_rejections": int(g["rejected_benign"].sum()), "constraint_rejections": int(g["rejected_constraint"].sum()),
                    "budget_rejections": int(g["rejected_budget"].sum()),
                    "best_still_attack": bool(hb["still_attack"].all()),
                    "heldout_top10_shift_median": float((1 - hb["heldout_top10_jaccard_mean"]).median()),
                    "heldout_spearman_shift_median": float(hb["spearman_shift"].median()),
                    "heldout_spearman_shift_max": float(hb["spearman_shift"].max()),
                    "exceeds_top10": int(hb["exceeds_heldout_top10"].sum()), "exceeds_spearman": int(hb["exceeds_heldout_spearman"].sum()),
                    "exceeds_both": int(hb["exceeds_heldout_both"].sum())})
    return out


def main() -> None:
    run_dir = Path(sys.argv[1])
    spec = json.loads((ROOT / "experiments" / "step6_g1_spec_v3.json").read_text(encoding="utf-8"))
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    t = load_tasks(run_dir)
    h = load_heldout(run_dir)
    flows_by_variant = t.groupby("variant")["flow"].nunique().to_dict()
    family = [m for m in spec["p2_family"] if m.split("|")[0] in flows_by_variant]
    res = {"run_dir": str(run_dir), "state": status.get("state"), "tasks_with_searches": int(len(t)),
           "p1": p1(h, flows_by_variant), "p2_family": family, "p2": p2(h, family),
           "budget_a_check": {"lime_success_runs": int(h[(h["budget"] == "A")]["lime_success"].sum()),
                              "note": "E0 Budget A found no D8 candidate among all legal Budget-A candidates; 0 is expected by construction"},
           "calls_matched_exploratory": calls_matched(run_dir, t), "descriptive": descriptive(t, h)}
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run_dir.parent / f"analysis_{run_dir.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("state", "tasks_with_searches", "budget_a_check", "p2")}, indent=1, default=str))


if __name__ == "__main__":
    main()
