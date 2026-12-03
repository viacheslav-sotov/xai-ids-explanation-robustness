"""DEF-2-U DEFENDER-SIDE EVALUATION and analysis (spec experiments/def2u_spec_v3.json). Runs only after the attacker's search
is frozen (search_manifest.json); applies held-out D8, fresh-seed D14 and the frozen deployed DEF-2 screen ONCE to every
unique checkpoint-best candidate, then analyses. UNCONSTRAINED DIAGNOSTIC.

    python experiments/run_guarded.py experiments/unsw_def2u_evaluate.py --evaluate <run>
    python experiments/run_guarded.py experiments/unsw_def2u_evaluate.py --analyze <run>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import def2u_attacker as att  # noqa: E402  (plan_tasks, constants and the frozen task files)
from experiments import unsw_def2_adaptive as d2a  # noqa: E402  (FrozenScreen, check_screen_identity: the deployed DEF-2)
from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_exhaustive as ex  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

KEY = att.KEY
HELDOUT, PART_B, CONFIRM = (22, 33, 44, 55), (11, 22, 33, 44, 55), (401, 402, 403, 404)
G4_RUN = ROOT / "results" / "v3_runs_g4" / "g4v3_primary_20261119_045238"
G2_RUN = ROOT / "results" / "v3_runs_g2" / "g2_20261123_160123"
D2A_RUN = ROOT / "results" / "v3_runs_def2_adaptive" / "d2a_20261124_000207"
DEF2_RUN = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635"


class D2UEvalError(RuntimeError):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_frozen_search(run: Path) -> dict[str, Any]:
    mpath = run / "search_manifest.json"
    if not mpath.exists():
        raise D2UEvalError("search not frozen (no search_manifest.json)")
    if sha(mpath) != (run / "search_manifest.sha256").read_text(encoding="utf-8").strip():
        raise D2UEvalError("search_manifest.json changed")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    bad = [t for t, h in man["tasks"].items() if sha(run / att.TASKS_DIR / f"{t}.json") != h]
    if bad or man["substitute_sha256"] != sha(run / "substitute.json") or man["attacker_parts_sha256"] != sha(run / "attacker_parts.json"):
        raise D2UEvalError(f"frozen search files changed ({len(bad)} tasks)")
    return man


def evaluate(run: Path, log=print) -> dict[str, Any]:
    if (run / "evaluation_status.json").exists() or (run / "evaluation_started.json").exists():
        raise D2UEvalError("the deployed DEF-2 evaluation has already been run (or started) on this run; it is run once")
    man = verify_frozen_search(run)
    rn.atomic_write_text(run / "evaluation_started.json", rn.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                                                                    "search_manifest_sha256": sha(run / "search_manifest.json")}))
    sel = att.selection(run)
    model = fm.load_final_model("random_forest", "full42")
    policy = g4v3.policy_for(g4v3.load_base(g4v3.load_spec()), "full42")
    X_all = vd.load_official_train().set_index("id")[vd.feature_order()]
    X = X_all.loc[sel["flows"]]
    train = ncv.load_v3_train(ncv.load_protocol())
    exp = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run / "heldout_cache.jsonl"))
    screen = d2a.FrozenScreen(train["X"])
    identity = d2a.check_screen_identity(screen, X_all, 5)
    screen.seconds.clear()
    prob = lambda row: float(model.predict_attack_proba(row.to_frame().T)[0])  # noqa: E731
    tasks = att.plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    if set(man["tasks"]) != {t["task_id"] for t in tasks}:
        raise D2UEvalError("search manifest does not list exactly the planned tasks")
    unique, ck_rows, acct = {}, [], {"lime_calls": 0, "lime_objective": 0, "lime_substitute_screen": 0, "treeshap_calls": 0,
                                     "model_queries_detection_check": 0, "substitute_screenings": 0}
    for task in tasks:
        rec = json.loads((run / att.TASKS_DIR / f"{task['task_id']}.json").read_text(encoding="utf-8"))
        for k in acct:
            acct[k] += rec.get("accounting", {}).get(k, 0)
        original = X.loc[task["sample_position"]].copy()
        for cp, best in rec.get("checkpoints", {}).items():
            row = {"task_id": task["task_id"], "flow": task["sample_position"], "method": task["method"], "seed": task["seed"], "checkpoint": int(cp),
                   "best_score": best["best_score"], "candidate_is_original": best["candidate_is_original"], "at_call": best["at_call"],
                   "substitute_T": best["T"], "calls_used": rec["calls"], "stopped_reason": rec["stopped_reason"]}
            if not best["candidate_is_original"]:
                cand = g4.apply_changes(original, best["changes"])
                uid = f"{KEY}:s{task['sample_position']}_{ex.key_sha(policy.key(cand))}"
                row["candidate_uid"] = uid
                if uid not in unique:
                    ok, why = policy.check(original, cand)
                    p = prob(cand)
                    if not ok or p < 0.5:
                        raise D2UEvalError(f"{uid}: outside the policy ({why}) or not an attack (p={p})")
                    summ = policy.summary(original, cand)
                    unique[uid] = {"candidate_uid": uid, "model_key": KEY, "sample_position": task["sample_position"], "original_row": original,
                                   "candidate_row": cand, "search_seed_objective": best["best_score"], "substitute_T": best["T"],
                                   "p_attack_candidate": p, "physical_status": pr.physical_report(original, cand)["status"],
                                   "n_changed": summ["n_changed"], "max_relative_change": summ["max_relative_change"],
                                   "changed_features": ";".join(summ["changed_features"]), "changes_json": json.dumps(summ["changes"], sort_keys=True),
                                   "sttl_original": float(original["sttl"]), "sttl_candidate": float(cand["sttl"]), "physically_valid_claimed": False,
                                   "found_by_method": task["method"], "found_by_seed": task["seed"], "first_checkpoint": int(cp)}
            ck_rows.append(row)
    cands = list(unique.values())
    key_fn = lambda r_: vx.vector_key(r_, vd.feature_order())  # noqa: E731
    t0 = time.perf_counter()
    if not cands:
        raise D2UEvalError("no checkpoint candidate at all: nothing to evaluate (report as zero; checked before any deployed screening)")
    ev = ho.evaluate_candidates(cands, exp.cached, heldout_seeds=HELDOUT, part_b_seeds=PART_B, search_seed=sel["search_seed"], key_fn=key_fn)
    summ = pd.DataFrame(ev["summary"])
    summ["d8_diagnostic"] = summ["exceeds_heldout_both"].astype(bool)
    flagged = [{k: c[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
               for c in cands if c["candidate_uid"] in set(summ.loc[summ["d8_diagnostic"], "candidate_uid"])]
    conf = pd.DataFrame(ho.evaluate_candidates(flagged, exp.cached, heldout_seeds=CONFIRM, part_b_seeds=CONFIRM, search_seed=sel["search_seed"],
                                               key_fn=key_fn)["summary"]) if flagged else pd.DataFrame()
    passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
    summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
    summ["confirmed_d8_diagnostic"] = summ["d8_diagnostic"] & summ["candidate_uid"].isin(passed)
    held_seconds = time.perf_counter() - t0
    # the deployed DEF-2, once, on every unique checkpoint-best candidate
    t1 = time.perf_counter()
    rs = []
    for uid in sorted(unique):
        r = screen(unique[uid]["candidate_row"])
        rs.append({"candidate_uid": uid, "deployed_T": r["T"], "deployed_flagged": r["flagged"], "deployed_argmax": r["argmax"],
                   **{f"deployed_{k}": v for k, v in r["scores"].items()}, "shap_gap": r["shap_gap"]})
    rs = pd.DataFrame(rs)
    screen_seconds = time.perf_counter() - t1
    summ = summ.merge(rs[["candidate_uid", "deployed_T", "deployed_flagged"]], on="candidate_uid", how="left")
    summ["transfer_success"] = summ["confirmed_d8_diagnostic"].astype(bool) & ~summ["deployed_flagged"].astype(bool)
    rn.atomic_write_csv_gz(run / f"checkpoints_{KEY}.csv.gz", ck_rows)
    rn.atomic_write_csv_gz(run / f"heldout_{KEY}.csv.gz", summ.to_dict("records"))
    rn.atomic_write_csv_gz(run / f"heldout_per_seed_{KEY}.csv.gz", ev["per_seed"])
    rn.atomic_write_csv_gz(run / f"noise_bands_{KEY}.csv.gz", ev["bands"])
    rn.atomic_write_csv_gz(run / f"deployed_screen_{KEY}.csv.gz", rs.to_dict("records"))
    if len(conf):
        rn.atomic_write_csv_gz(run / f"confirmation_{KEY}.csv.gz", conf.to_dict("records"))
    not_repro = int((summ["search_score_reproduced"] == False).sum())  # noqa: E712
    status = {"state": "complete" if not not_repro else "failed_reproduction", "tasks": len(tasks), "unique_candidates": len(cands),
              "d8_candidates": int(summ["d8_diagnostic"].sum()), "confirmed_candidates": int(summ["confirmed_d8_diagnostic"].sum()),
              "deployed_flagged": int(rs["deployed_flagged"].sum()), "transfer_success_candidates": int(summ["transfer_success"].sum()),
              "objective_not_reproduced": not_repro, "screen_identity_max_diff": identity, "search_accounting": acct,
              "evaluation_accounting": {"heldout_cache_entries": len(exp.cache.entries), "deployed_screenings": len(rs),
                                        "deployed_lime_calls": 4 * len(rs), "deployed_treeshap_calls": len(rs)},
              "heldout_seconds": round(held_seconds, 1), "deployed_screen_seconds": round(screen_seconds, 1),
              "search_manifest_sha256": sha(run / "search_manifest.json"), "model_sha256_after_run": fm.file_sha256(fm.model_path("random_forest", "full42")),
              "official_test_used": False, "finished_utc": datetime.now(timezone.utc).isoformat()}
    rn.atomic_write_text(run / "evaluation_status.json", rn.dumps(status))
    return status


# ----------------------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def clopper_pearson(k: int, n: int) -> list[float]:
    from scipy.stats import beta
    return [round(float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, 4), round(float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0, 4)]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def _bool(s):
    return s.astype(str).str.lower() == "true"


def flows_by_checkpoint(ck: pd.DataFrame, success_uids: set, checkpoints) -> dict[int, set]:
    ck = ck[ck["candidate_uid"].notna()]
    """Flows whose checkpoint-best candidate AT checkpoint c is in success_uids (the G4 / DEF-2-A counting rule)."""
    return {int(c): set(int(f) for f in ck.loc[(ck["checkpoint"] == c) & ck["candidate_uid"].isin(success_uids), "flow"]) for c in checkpoints}


def baselines(flows) -> dict[str, Any]:
    """Frozen earlier results, read only: per-flow success sets."""
    out = {}
    g4h = pd.read_csv(G4_RUN / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    g4conf = set(g4h.loc[_bool(g4h["confirmed_d8_diagnostic"]), "candidate_uid"])
    g4ck = pd.read_csv(G4_RUN / f"checkpoints_{KEY}.csv.gz")
    g4ck = g4ck[g4ck["variant"] == KEY]
    out["G4"] = {int(c): sorted(s) for c, s in flows_by_checkpoint(g4ck, g4conf, (25, 50, 100)).items()}
    g2h = pd.read_csv(G2_RUN / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    g2conf = set(g2h.loc[_bool(g2h["confirmed_d8_diagnostic"]), "candidate_uid"])
    g2ck = pd.read_csv(G2_RUN / f"checkpoints_{KEY}.csv.gz")
    out["G2"] = {int(c): sorted(s) for c, s in flows_by_checkpoint(g2ck, g2conf, sorted(g2ck["checkpoint"].unique())).items()}
    a = pd.read_csv(DEF2_RUN / "evaluation_audit_scores.csv.gz", float_precision="round_trip")
    a = a[(a["set"] == "g4_candidates") & (a["model"] == "random_forest")]
    unflag = set(a.loc[~(a["T"] > 0.995), "row_key"])
    out["DEF2_nonadaptive"] = sorted(flows_by_checkpoint(g4ck, g4conf & unflag, (100,))[100])
    dh = pd.read_csv(D2A_RUN / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    dsucc = set(dh.loc[_bool(dh["adaptive_success"]), "candidate_uid"])
    dck = pd.read_csv(D2A_RUN / f"checkpoints_{KEY}.csv.gz")
    out["DEF2A"] = {int(c): sorted(s) for c, s in flows_by_checkpoint(dck, dsucc, (25, 50, 100, 125, 250, 500)).items()}
    dconf = set(dh.loc[_bool(dh["confirmed_d8_diagnostic"]), "candidate_uid"])
    out["DEF2A_confirmed_any_flag"] = {int(c): sorted(s) for c, s in flows_by_checkpoint(dck, dconf, (25, 50, 100, 125, 250, 500)).items()}
    return out


def analyze(run: Path) -> dict[str, Any]:
    status = json.loads((run / "evaluation_status.json").read_text(encoding="utf-8"))
    sel = att.selection(run)
    n = len(sel["flows"])
    h = pd.read_csv(run / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    for c in ("d8_diagnostic", "confirmed_d8_diagnostic", "deployed_flagged", "transfer_success"):
        h[c] = _bool(h[c])
    ck = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    cps = sel["checkpoints"]
    succ = flows_by_checkpoint(ck, set(h.loc[h["transfer_success"], "candidate_uid"]), cps)
    conf = flows_by_checkpoint(ck, set(h.loc[h["confirmed_d8_diagnostic"], "candidate_uid"]), cps)
    res = {"label": json.loads(att.SPEC_PATH.read_text(encoding="utf-8"))["label"], "flows": n,
           "per_checkpoint": {int(c): {"confirmed_flows": len(conf[c]), "transfer_success_flows": len(succ[c]),
                                       "transfer_success_wilson95": wilson(len(succ[c]), n), "flows": sorted(succ[c])} for c in cps}}
    top = max(cps)
    cum = set().union(*[set(int(f) for f in ck.loc[ck["candidate_uid"].isin(set(h.loc[h["transfer_success"], "candidate_uid"])), "flow"])])
    res["descriptive_any_checkpoint_transfer_flows"] = len(cum)
    res["primary"] = {"transfer_success_flows": len(succ[top]), "of": n, "wilson95": wilson(len(succ[top]), n),
                      "clopper_pearson95": clopper_pearson(len(succ[top]), n), "flows": sorted(succ[top]),
                      "confirmed_flows_any_flag": len(conf[top])}
    res["candidates"] = {"unique": int(len(h)), "d8": int(h["d8_diagnostic"].sum()), "confirmed": int(h["confirmed_d8_diagnostic"].sum()),
                         "deployed_flagged_all": int(h["deployed_flagged"].sum()), "deployed_flagged_confirmed": int((h["deployed_flagged"] & h["confirmed_d8_diagnostic"]).sum()),
                         "transfer_success": int(h["transfer_success"].sum())}
    sub_tau = json.loads((run / "substitute.json").read_text(encoding="utf-8"))["tau"]
    res["substitute_vs_deployed"] = {"note": "every evaluated candidate was unflagged by the substitute at search time (checkpoint rule)",
                                     "deployed_flag_rate_all": round(float(h["deployed_flagged"].mean()), 4) if len(h) else None,
                                     "deployed_flag_rate_confirmed": round(float(h.loc[h["confirmed_d8_diagnostic"], "deployed_flagged"].mean()), 4)
                                     if h["confirmed_d8_diagnostic"].any() else None, "substitute_tau": sub_tau,
                                     "substitute_T_quartiles": [float(x) for x in h["substitute_T"].quantile([0.25, 0.5, 0.75])] if len(h) else None,
                                     "deployed_T_quartiles": [float(x) for x in h["deployed_T"].quantile([0.25, 0.5, 0.75])] if len(h) else None}
    c = h[h["confirmed_d8_diagnostic"]]
    s = h[h["transfer_success"]]
    res["sttl"] = {"confirmed_with_254_to_255": int(((c["sttl_original"] == 254) & (c["sttl_candidate"] == 255)).sum()), "confirmed": int(len(c)),
                   "success_with_254_to_255": int(((s["sttl_original"] == 254) & (s["sttl_candidate"] == 255)).sum()), "successes": int(len(s))}
    res["physical_status"] = {"all": h["physical_status"].value_counts().to_dict(), "confirmed": c["physical_status"].value_counts().to_dict()}
    if not sel.get("smoke"):
        base = baselines(sel["flows"])
        res["baselines"] = {"G4_at_100": len(base["G4"][100]), "G2": {k: len(v) for k, v in base["G2"].items()},
                            "DEF2_nonadaptive": len(base["DEF2_nonadaptive"]), "DEF2A": {k: len(v) for k, v in base["DEF2A"].items()}}
        S = succ[top]
        comp = {}
        for name, B in (("vs_G4_at_100_equal_candidates", set(base["G4"][100])), ("vs_DEF2_nonadaptive", set(base["DEF2_nonadaptive"])),
                        ("vs_DEF2A_at_500_equal_candidates_and_LIME", set(base["DEF2A"][500])), ("vs_G2_at_300", set(base["G2"].get(300, [])))):
            b, cc = len(B - S), len(S - B)
            comp[name] = {"baseline_flows": len(B), "def2u_flows": len(S), "baseline_only": b, "def2u_only": cc, "both": len(B & S), "mcnemar_exact_p": mcnemar(b, cc)}
        for cp in cps:
            B = set(base["DEF2A"].get(int(cp), []))
            comp[f"vs_DEF2A_equal_LIME_{cp}"] = {"baseline_flows": len(B), "def2u_flows": len(succ[cp]), "baseline_only": len(B - succ[cp]),
                                                 "def2u_only": len(succ[cp] - B), "mcnemar_exact_p": mcnemar(len(B - succ[cp]), len(succ[cp] - B))}
        if 100 in succ:
            B = set(base["G4"][100])
            comp["vs_G4_equal_LIME_100"] = {"baseline_flows": len(B), "def2u_flows": len(succ[100]), "baseline_only": len(B - succ[100]),
                                            "def2u_only": len(succ[100] - B), "mcnemar_exact_p": mcnemar(len(B - succ[100]), len(succ[100] - B))}
        res["comparisons"] = comp
        res["baseline_flow_sets"] = base
    sub = json.loads((run / "substitute.json").read_text(encoding="utf-8"))
    res["compute"] = {"search": status["search_accounting"], "attacker_calibration_lime_calls": sub["lime_calls"],
                      "evaluation": status["evaluation_accounting"],
                      "def2a_reference_per_task": "5 LIME (1 objective + 4 deployed-seed screen) + 1 TreeSHAP of the target per candidate; no calibration cost"}
    rn.atomic_write_text(run / "analysis.json", rn.dumps(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluate", metavar="RUN")
    ap.add_argument("--analyze", metavar="RUN")
    a = ap.parse_args()
    if a.evaluate:
        print(json.dumps(evaluate((ROOT / a.evaluate).resolve()), default=str)[:3000])
    elif a.analyze:
        print(json.dumps(analyze((ROOT / a.analyze).resolve()), default=str)[:6000])
    else:
        ap.error("choose --evaluate or --analyze")


if __name__ == "__main__":
    main()
