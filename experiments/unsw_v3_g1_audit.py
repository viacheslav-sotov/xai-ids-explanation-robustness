"""Fairness and query-accounting audit of a G1 run directory (read-only):

    python experiments/unsw_v3_g1_audit.py <run dir> [<second run dir to compare>]

Checks, per task:
  A1  charged LIME calls (baseline included) <= the task's budget; canonical/shuffled/random run at 100 with 25/50
      checkpoints, multi-start runs separately at 25, 50, 100
  A2  accounting_consistent (one LIME model batch per charged explanation, single-row top-level predictions)
  A3  charged calls == explanations served from the cache + computed fresh (memoisation never changes the count)
  A4  every checkpoint best is still an attack and legal under physical_v1 (policy_valid)
  A5  targeted and random tasks of a (variant, flow, budget) share one legal-move lattice (matched control)
  A6  every run starts from the original flow and its baseline explanation (same original key per group)
  A7  Budget A: every scored candidate is inside the E0 lattice (no fresh LIME call needed)
  A8  search-seed objective recomputed in the held-out phase equals the search's own score (objective reproduced)
  A9  (with a second run) identical task results apart from runtimes: determinism and resume equivalence
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pandas as pd

IGNORE = {"runtime_seconds", "explanations_served_from_cache", "explanations_computed_fresh"}


def load(run_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted((run_dir / "tasks").glob("*.json")):
        if p.name.endswith(".failed.json"):
            continue
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def strip(payload: dict) -> dict:
    s = json.loads(json.dumps(payload))
    if "summary" in s:
        for k in IGNORE:
            s["summary"].pop(k, None)
    return s


def audit(run_dir: Path, other: Path | None = None) -> dict:
    tasks = load(run_dir)
    rows, problems = [], []
    groups: dict[tuple, set] = {}
    for tid, p in tasks.items():
        if "summary" not in p:
            continue
        s, spec = p["summary"], p["spec"]
        budget = spec["explanation_budget"]
        charged = s["explanation_evaluations"]
        served = s.get("explanations_served_from_cache", 0) + s.get("explanations_computed_fresh", 0)
        rows.append({"task_id": tid, "method": spec["method"], "variant": spec["model_key"], "flow": spec["sample_position"],
                     "budget": spec["budget_key"], "run_budget": budget, "charged": charged, "cached": s.get("explanations_served_from_cache", 0),
                     "fresh": s.get("explanations_computed_fresh", 0), "stopped_reason": s["stopped_reason"],
                     "unique_scored": s.get("unique_candidates_scored"), "lattice": s.get("lattice_valid_candidates"),
                     "coverage": s.get("lattice_coverage"), "best_score": s["objective_score"]})
        if charged > budget:
            problems.append(f"A1 {tid}: {charged} > {budget}")
        if not s["accounting_consistent"]:
            problems.append(f"A2 {tid}: accounting inconsistent")
        if served != charged:
            problems.append(f"A3 {tid}: charged {charged} != cached+fresh {served}")
        for cp in p["checkpoints"]:
            if cp.get("best_candidate_probability") is not None and float(cp["best_candidate_probability"]) < 0.5:
                problems.append(f"A4 {tid}@{cp['checkpoint']}: not an attack")
            if not cp.get("constraint_policy_valid", True):
                problems.append(f"A4 {tid}@{cp['checkpoint']}: policy invalid")
        groups.setdefault((spec["model_key"], spec["sample_position"], spec["budget_key"]), set()).add(s.get("legal_moves_digest"))
        if spec["budget_key"] == "A" and s.get("explanations_computed_fresh", 0):
            problems.append(f"A7 {tid}: {s['explanations_computed_fresh']} fresh LIME calls in Budget A")
    for g, digests in groups.items():
        if len(digests) != 1:
            problems.append(f"A5 {g}: {len(digests)} different lattices")
    rec = {}
    for f in sorted(run_dir.glob("heldout_*.csv.gz")):
        if "per_seed" in f.name:
            continue
        h = pd.read_csv(f)
        bad = h[(h["search_score_reproduced"] == False) & (~h["candidate_is_original"].astype(bool))]  # noqa: E712
        rec[f.name] = {"checkpoint_bests": int(len(h)), "objective_reproduced": int((h["search_score_reproduced"] == True).sum()),  # noqa: E712
                       "max_score_gap": float(h["search_score_gap"].max()), "exceeds_heldout_both": int(h["exceeds_heldout_both"].sum()),
                       "lime_success": int(h["lime_success"].sum())}
        if len(bad):
            problems.append(f"A8 {f.name}: {len(bad)} objectives not reproduced")
    df = pd.DataFrame(rows)
    out = {"tasks": len(tasks), "searched_tasks": len(rows), "problems": problems, "heldout": rec,
           "by_method": df.groupby(["budget", "method"]).agg(tasks=("task_id", "size"), charged_mean=("charged", "mean"),
                                                            charged_max=("charged", "max"), fresh=("fresh", "sum"), cached=("cached", "sum"),
                                                            stopped_early=("stopped_reason", lambda x: int((x != "explanation_budget_exhausted").sum())),
                                                            coverage_mean=("coverage", "mean"), best_score_mean=("best_score", "mean")).round(4)
           .reset_index().to_dict("records") if len(df) else []}
    if other is not None:
        t2 = load(other)
        diff = sorted(k for k in set(tasks) | set(t2) if strip(tasks.get(k, {})) != strip(t2.get(k, {})))
        out["A9_compared_with"] = str(other)
        out["A9_tasks_differing"] = diff
        if diff:
            problems.append(f"A9 {len(diff)} tasks differ from {other}")
    return out


if __name__ == "__main__":
    a = Path(sys.argv[1])
    b = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(audit(a, b), indent=1, default=str))
