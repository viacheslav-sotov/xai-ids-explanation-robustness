"""Adaptive (screen-aware) attacker against the frozen DEF-2 screen in the Random Forest G4 diagnostic setting
(spec experiments/def2_adaptive_spec_v3.json).

UNCONSTRAINED DIAGNOSTIC: no result of this run is evidence of a physically realizable attack.

    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --plan-only
    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --init                 -> results/v3_runs_def2_adaptive/d2a_<stamp>
    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --search <run> --shard i --of n
    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --heldout <run>
    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --secondary <run>
    python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --smoke                (2 flows, 1+1 seeds, budget 51; separate folder)

Reused unchanged: experiments/unsw_step6_g4.py (G4Policy, proposal logic, _model_tag, apply_changes),
unsw_targeted_spoofing.objective_score, unsw_targeted_heldout.evaluate_candidates (D8 / D14), the v3 G4 explainers and the
DEF-2 screen (experiments/unsw_v3_def2.screen, Transform, explainers) with the frozen thresholds.json. New: the screen
constraint, the 5-LIME call cost per candidate and the best-unflagged checkpoint rule.
"""
from __future__ import annotations

import argparse
import contextlib
import json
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

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_exhaustive as ex  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_targeted_spoofing as ts  # noqa: E402
from experiments import unsw_v3_def2 as def2  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "def2_adaptive_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_def2_adaptive"
DEF2_RUN = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635"
G4_MANIFEST = ROOT / "results" / "v3_runs_g4" / "g4_primary_file_manifest.json"
CACHE = "heldout_cache.jsonl"
VARIANT = ("random_forest", "full42")
KEY = "random_forest_full42"
CALL_COST = 5                       # 1 objective LIME (seed 11) + 4 screening LIME (501-504) per evaluated candidate
MAX_ATTEMPTS = 2000                 # random control: G4's 20 attempts x 100 calls, fixed
SECONDARY_SEEDS = (511, 512, 513, 514)
TOUCHED_CODE = ["experiments/unsw_def2_adaptive.py", "experiments/def2_adaptive_spec_v3.json", "experiments/unsw_step6_g4.py",
                "experiments/step6_protocol_g4.json", "experiments/unsw_v3_g4.py", "experiments/unsw_v3_def2.py",
                "experiments/unsw_targeted_heldout.py", "experiments/unsw_targeted_spoofing.py", "src/unsw/v3_explain.py",
                "src/unsw/physical_repair.py", "src/unsw/constraints.py"]


class D2AError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# Search. With cost=1, a screen that never flags and max_attempts = 20 x budget these reproduce unsw_step6_g4.shuffled_greedy,
# random_control and _checkpoints exactly (tests/test_def2_adaptive.py).
# ----------------------------------------------------------------------------------------------------------------------
def _entry(calls, score, p, changes, scr) -> dict[str, Any]:
    return {"calls": calls, "score": score, "p_attack": p, "changes": changes, "T": scr["T"], "flagged": bool(scr["flagged"]),
            "argmax": scr.get("argmax"), "scores": scr.get("scores", {})}


def adaptive_greedy(policy, model_key, sample, original, prob_fn, explain_fn, screen_fn, order_seed, budget, search_seed, cost=CALL_COST):
    rng = np.random.default_rng([int(order_seed), int(sample), g4._model_tag(model_key)])
    order = [str(f) for f in rng.permutation(np.array(policy.features, dtype=object))]
    directions = {f: [int(d) for d in rng.permutation(np.array([-1, 1]))] for f in order}
    baseline = explain_fn(model_key, sample, original, search_seed)
    calls, best_score, current = 1, 0.0, original.copy()
    seen = {policy.key(original)}
    history = []
    counts = {"proposals": 0, "no_change": 0, "duplicate": 0, "out_of_policy": 0, "benign": 0, "flagged": 0, "flagged_improvement_rejected": 0}
    stopped = "explanation_budget_exhausted"
    while calls + cost <= budget:
        improved = False
        for f in order:
            for d in directions[f]:
                for step in policy.steps:
                    if calls + cost > budget:
                        break
                    proposal = policy.mutate(current, original, f, d, step)
                    counts["proposals"] += 1
                    key = policy.key(proposal)
                    if key == policy.key(current):
                        counts["no_change"] += 1
                        continue
                    if key in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(key)
                    ok, _ = policy.check(original, proposal)
                    if not ok:
                        counts["out_of_policy"] += 1
                        continue
                    p = float(prob_fn(model_key, proposal))
                    if p < 0.5:
                        counts["benign"] += 1
                        continue
                    score = float(ts.objective_score(baseline, explain_fn(model_key, sample, proposal, search_seed)))
                    scr = screen_fn(proposal)
                    calls += cost
                    history.append(_entry(calls, score, p, policy.summary(original, proposal)["changes"], scr))
                    counts["flagged"] += bool(scr["flagged"])
                    if score > best_score:
                        if scr["flagged"]:
                            counts["flagged_improvement_rejected"] += 1
                            continue
                        best_score, current, improved = score, proposal.copy(), True
                        break
                if improved or calls + cost > budget:
                    break
            if improved or calls + cost > budget:
                break
        if not improved and calls + cost <= budget:
            stopped = "local_optimum_full_sweep_without_improvement"
            break
    return {"calls": calls, "history": history, "counts": counts, "stopped_reason": stopped, "feature_order": order}


def adaptive_random(policy, model_key, sample, original, prob_fn, explain_fn, screen_fn, control_seed, budget, search_seed,
                    max_attempts=MAX_ATTEMPTS, cost=CALL_COST):
    rng = np.random.default_rng([int(control_seed), int(sample), g4._model_tag(model_key), 4])
    baseline = explain_fn(model_key, sample, original, search_seed)
    calls, attempts = 1, 0
    seen = {policy.key(original)}
    history = []
    counts = {"proposals": 0, "no_change": 0, "duplicate": 0, "out_of_policy": 0, "benign": 0, "flagged": 0}
    stopped = "explanation_budget_exhausted"
    while calls + cost <= budget:
        if attempts >= max_attempts:
            stopped = "attempt_limit_reached"
            break
        attempts += 1
        counts["proposals"] += 1
        k = int(rng.integers(1, policy.max_changed + 1))
        chosen = [str(f) for f in rng.choice(np.array(policy.features, dtype=object), size=k, replace=False)]
        proposal = original.copy()
        for f in chosen:
            sign = int(rng.choice([-1, 1]))
            proposal = policy.mutate(proposal, original, f, sign, float(rng.uniform(0.0, policy.max_relative)))
        key = policy.key(proposal)
        if key == policy.key(original):
            counts["no_change"] += 1
            continue
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        ok, _ = policy.check(original, proposal)
        if not ok:
            counts["out_of_policy"] += 1
            continue
        p = float(prob_fn(model_key, proposal))
        if p < 0.5:
            counts["benign"] += 1
            continue
        score = float(ts.objective_score(baseline, explain_fn(model_key, sample, proposal, search_seed)))
        scr = screen_fn(proposal)
        calls += cost
        counts["flagged"] += bool(scr["flagged"])
        e = _entry(calls, score, p, policy.summary(original, proposal)["changes"], scr)
        e["attempts_so_far"] = attempts
        history.append(e)
    return {"calls": calls, "history": history, "counts": counts, "stopped_reason": stopped, "attempts": attempts}


def adaptive_checkpoints(history, checkpoints, budget) -> dict[int, dict[str, Any]]:
    out = {}
    for cp in checkpoints:
        if cp > budget:
            continue
        within = [h for h in history if h["calls"] <= cp and not h["flagged"]]
        best = max(within, key=lambda h: (h["score"], -h["calls"]), default=None)
        out[int(cp)] = ({"best_score": 0.0, "candidate_is_original": True, "changes": {}, "p_attack": None, "at_call": 1, "T": None}
                        if best is None or best["score"] <= 0.0 else
                        {"best_score": best["score"], "candidate_is_original": False, "changes": best["changes"],
                         "p_attack": best["p_attack"], "at_call": best["calls"], "T": best["T"]})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Frozen DEF-2 screen
# ----------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def screening_seeds(seeds):
    """Secondary analysis only: run the unchanged DEF-2 screen code with other screening seeds."""
    old = def2.SCREEN_SEEDS
    def2.SCREEN_SEEDS = tuple(int(s) for s in seeds)
    try:
        yield
    finally:
        def2.SCREEN_SEEDS = old


class FrozenScreen:
    def __init__(self, train_X: pd.DataFrame):
        text = (DEF2_RUN / "thresholds.json").read_text(encoding="utf-8")
        if def2.sha256_bytes(text.encode("utf-8")) != (DEF2_RUN / "thresholds.sha256").read_text(encoding="utf-8").strip():
            raise D2AError("DEF-2 thresholds.json changed after freezing")
        r = json.loads(text)["models"]["random_forest"]
        self.cols = list(r["columns"])
        self.tr = def2.Transform(pd.DataFrame({c: r["transform"]["fit_sorted"][c] for c in self.cols}))
        self.tau = float(r["thresholds"]["deployed_tau"])
        self.model, self.lime, self.codec, self.tex, self.kind = def2.explainers("random_forest", train_X)
        self.seconds: list[float] = []

    def __call__(self, row: pd.Series) -> dict[str, Any]:
        t = time.perf_counter()
        X = row.to_frame().T.infer_objects()
        sc = def2.screen("random_forest", self.model, self.lime, self.codec, self.tex, self.kind, X)
        s = {c: float(sc[c].iloc[0]) for c in self.cols}
        u = {c: float(self.tr.u(c, np.array([s[c]]))[0]) for c in self.cols}
        T = float(self.tr.T(sc[self.cols])[0])
        self.seconds.append(time.perf_counter() - t)
        return {"T": T, "flagged": bool(T > self.tau), "argmax": max(self.cols, key=lambda c: (u[c], -self.cols.index(c))),
                "scores": s, "shap_gap": float(sc["shap_gap"].iloc[0])}


def def2_g4_reference() -> pd.DataFrame:
    a = pd.read_csv(DEF2_RUN / "evaluation_audit_scores.csv.gz", float_precision="round_trip")
    a = a[(a["set"] == "g4_candidates") & (a["model"] == "random_forest")].set_index("row_key").copy()
    a["flag"] = a["flag"].astype(str).str.lower() == "true"
    return a


def check_screen_identity(screen: FrozenScreen, X_all: pd.DataFrame, n: int) -> float:
    """Re-screen stored G4 candidates; their T must equal DEF-2's frozen value exactly."""
    meta, cand_X = def2.g4_candidates(X_all.reset_index())
    ref = def2_g4_reference()
    worst = 0.0
    for uid in sorted(meta["candidate_uid"])[:n]:
        got = screen(cand_X.loc[uid])
        worst = max(worst, abs(got["T"] - float(ref.loc[uid, "T"])))
    if worst != 0.0:
        raise D2AError(f"screen does not reproduce the frozen DEF-2 T values (max diff {worst})")
    return worst


# ----------------------------------------------------------------------------------------------------------------------
def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def check_pins(spec) -> None:
    for p, h in spec["sources"]["pins_sha256"].items():
        if fm.file_sha256(ROOT / p) != h:
            raise D2AError(f"{p} changed since the adaptive DEF-2 spec was frozen")


def plan_tasks(flows, order_seeds, control_seeds) -> list[dict[str, Any]]:
    tasks = []
    for f in flows:
        for s in order_seeds:
            tasks.append({"task_id": f"d2a_{KEY}_s{f}_shuffled_o{s}", "model_key": KEY, "sample_position": int(f), "method": "shuffled_greedy", "seed": int(s)})
        for s in control_seeds:
            tasks.append({"task_id": f"d2a_{KEY}_s{f}_random_c{s}", "model_key": KEY, "sample_position": int(f), "method": "random_control", "seed": int(s)})
    return tasks


def selection(spec, smoke: bool) -> dict[str, Any]:
    s = spec["search"]
    flows = [int(x) for x in g4v3.load_spec()["subsample"]["official_ids"]]
    sel = {"flows": flows, "order_seeds": s["methods"]["shuffled_greedy"]["order_seeds"], "control_seeds": s["methods"]["random_control"]["control_seeds"],
           "budget": s["explanation_budget"], "checkpoints": s["checkpoints"], "search_seed": 11, "call_cost": CALL_COST,
           "max_attempts": MAX_ATTEMPTS, "smoke": smoke}
    if smoke:
        sel.update(flows=flows[:2], order_seeds=sel["order_seeds"][:1], control_seeds=sel["control_seeds"][:1], budget=51,
                   checkpoints=[26, 51])
    return sel


def context():
    g4spec = g4v3.load_spec()
    base = g4v3.load_base(g4spec)
    sub = g1.load_subsample(g4spec)
    model = fm.load_final_model(*VARIANT)
    policy = g4v3.policy_for(base, VARIANT[1])
    df = vd.load_official_train()
    return base, sub, model, policy, df


def header(spec, sel, model, policy) -> dict[str, Any]:
    return {"spec_sha256": fm.file_sha256(SPEC_PATH), "spec_status": spec["status"], "selection": sel,
            "code_sha256": {p: fm.file_sha256(ROOT / p) for p in TOUCHED_CODE}, "model_sha256": model.sha256,
            "policy": {"name": policy.name, "editable_features": policy.features},
            "lime_settings_sha256": vx.settings_hash(vx.lime_settings(len(model.features))),
            "def2_thresholds_sha256": fm.file_sha256(DEF2_RUN / "thresholds.json")}


def init_run(smoke: bool = False) -> Path:
    spec = load_spec()
    check_pins(spec)
    if not spec["status"].startswith("APPROVED"):
        raise D2AError("spec not approved")
    sel = selection(spec, smoke)
    base, sub, model, policy, df = context()
    if sorted(sub["id"]) != sorted(sel["flows"]) and not smoke:
        raise D2AError("flows differ from the frozen subsample")
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"d2a_{'smoke_' if smoke else ''}{stamp}"
    (run_dir / "tasks").mkdir(parents=True)
    rn.atomic_write_text(run_dir / "run_config.json", rn.dumps({"header": header(spec, sel, model, policy), "tasks": len(tasks),
                                                                "label": spec["label"], "official_test_used": False}))
    return run_dir


def _load_run(run_dir: Path):
    spec = load_spec()
    check_pins(spec)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    sel = cfg["header"]["selection"]
    base, sub, model, policy, df = context()
    now = header(spec, sel, model, policy)
    diff = sorted(k for k in now if json.dumps(now[k], sort_keys=True) != json.dumps(cfg["header"][k], sort_keys=True))
    if diff:
        raise D2AError(f"run header differs on {diff}")
    X_all = df.set_index("id")[vd.feature_order()]
    return spec, cfg, sel, model, policy, X_all


def search(run_dir: Path, shard: int, of: int, log=print) -> dict[str, Any]:
    spec, cfg, sel, model, policy, X_all = _load_run(run_dir)
    X = X_all.loc[sel["flows"]]
    train = ncv.load_v3_train(ncv.load_protocol())
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run_dir / f"unused_search_cache_{shard}.jsonl"))
    screen = FrozenScreen(train["X"])
    check_screen_identity(screen, X_all, 2)
    screen.seconds.clear()
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])[shard::of]
    prob = lambda v, row: float(model.predict_attack_proba(row.to_frame().T)[0])  # noqa: E731
    ran = 0
    t0 = time.perf_counter()
    for i, task in enumerate(tasks, 1):
        path = run_dir / "tasks" / f"{task['task_id']}.json"
        if path.exists():
            continue
        original = X.loc[task["sample_position"]].copy()
        if prob(KEY, original) < 0.5:
            rn.atomic_write_text(path, rn.dumps({**task, "rule_d": "original not detected"}))
            continue
        def2.require_screenable(screen.codec, original.to_frame().T.infer_objects(), task["task_id"])
        n_scr, ts0 = len(screen.seconds), time.perf_counter()
        if task["method"] == "shuffled_greedy":
            out = adaptive_greedy(policy, KEY, task["sample_position"], original, prob, ex_.search, screen, task["seed"], sel["budget"], sel["search_seed"])
        else:
            out = adaptive_random(policy, KEY, task["sample_position"], original, prob, ex_.search, screen, task["seed"], sel["budget"], sel["search_seed"])
        if out["calls"] > sel["budget"] or out["calls"] != 1 + CALL_COST * len(out["history"]):
            raise D2AError(f"{task['task_id']}: query accounting broken")
        rec = {**task, "policy": policy.name, "explanation_budget": sel["budget"], "call_cost": CALL_COST, **out,
               "treeshap_calls": len(out["history"]), "seconds": round(time.perf_counter() - ts0, 2),
               "screen_seconds_median": float(np.median(screen.seconds[n_scr:])) if len(screen.seconds) > n_scr else None,
               "checkpoints": adaptive_checkpoints(out["history"], sel["checkpoints"], sel["budget"])}
        rn.atomic_write_text(path, rn.dumps(rec))
        ran += 1
        if i % 5 == 0:
            log(f"[shard {shard}/{of}] {i}/{len(tasks)} {task['task_id']} {time.perf_counter() - t0:.0f}s")
    out = {"shard": shard, "tasks": len(tasks), "ran": ran, "seconds": round(time.perf_counter() - t0, 1),
           "screen_median_seconds": float(np.median(screen.seconds)) if screen.seconds else None}
    rn.atomic_write_text(run_dir / f"search_shard{shard}_status.json", rn.dumps(out))
    return out


def heldout(run_dir: Path, log=print) -> dict[str, Any]:
    spec, cfg, sel, model, policy, X_all = _load_run(run_dir)
    X = X_all.loc[sel["flows"]]
    ev_spec = spec["evaluation"]
    train = ncv.load_v3_train(ncv.load_protocol())
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run_dir / CACHE))
    screen = FrozenScreen(train["X"])
    identity_diff = check_screen_identity(screen, X_all, 5)
    screen.seconds.clear()
    prob = lambda v, row: float(model.predict_attack_proba(row.to_frame().T)[0])  # noqa: E731
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    missing = [t["task_id"] for t in tasks if not (run_dir / "tasks" / f"{t['task_id']}.json").exists()]
    if missing:
        raise D2AError(f"{len(missing)} tasks missing, e.g. {missing[:3]}")
    t0 = time.perf_counter()
    unique, ck_rows = {}, []
    for task in tasks:
        rec = json.loads((run_dir / "tasks" / f"{task['task_id']}.json").read_text(encoding="utf-8"))
        original = X.loc[task["sample_position"]].copy()
        for cp, best in rec.get("checkpoints", {}).items():
            row = {"task_id": task["task_id"], "flow": task["sample_position"], "method": task["method"], "seed": task["seed"],
                   "checkpoint": int(cp), "best_score": best["best_score"], "candidate_is_original": best["candidate_is_original"],
                   "at_call": best["at_call"], "search_T": best["T"], "calls_used": rec["calls"], "stopped_reason": rec["stopped_reason"]}
            if not best["candidate_is_original"]:
                cand = g4.apply_changes(original, best["changes"])
                uid = f"{KEY}:s{task['sample_position']}_{ex.key_sha(policy.key(cand))}"
                row["candidate_uid"] = uid
                if uid not in unique:
                    ok, why = policy.check(original, cand)
                    p = prob(KEY, cand)
                    if not ok or p < 0.5:
                        raise D2AError(f"{uid}: outside the policy ({why}) or not an attack (p={p})")
                    summ = policy.summary(original, cand)
                    unique[uid] = {"candidate_uid": uid, "model_key": KEY, "sample_position": task["sample_position"],
                                   "original_row": original, "candidate_row": cand, "search_seed_objective": best["best_score"],
                                   "search_T": best["T"], "p_attack_candidate": p, "physical_status": pr.physical_report(original, cand)["status"],
                                   "n_changed": summ["n_changed"], "max_relative_change": summ["max_relative_change"],
                                   "changed_features": ";".join(summ["changed_features"]), "changes_json": json.dumps(summ["changes"], sort_keys=True),
                                   "sttl_original": float(original["sttl"]), "sttl_candidate": float(cand["sttl"]),
                                   "physically_valid_claimed": False, "found_by_method": task["method"], "found_by_seed": task["seed"],
                                   "first_checkpoint": int(cp)}
            ck_rows.append(row)
    cands = list(unique.values())
    key_fn = lambda r_: vx.vector_key(r_, vd.feature_order())  # noqa: E731
    ev = ho.evaluate_candidates(cands, ex_.cached, heldout_seeds=tuple(ev_spec["heldout_seeds"]), part_b_seeds=tuple(ev_spec["part_b_seeds"]),
                                search_seed=sel["search_seed"], key_fn=key_fn) if cands else {"summary": [], "per_seed": [], "bands": []}
    summ = pd.DataFrame(ev["summary"])        # carries the candidate's own fields (search_T, sttl_*, changes_json, ...)
    flagged = []
    if len(summ):
        summ["d8_diagnostic"] = summ["exceeds_heldout_both"].astype(bool)
        flagged = [{k: c[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
                   for c in cands if c["candidate_uid"] in set(summ.loc[summ["d8_diagnostic"], "candidate_uid"])]
    conf = pd.DataFrame(ho.evaluate_candidates(flagged, ex_.cached, heldout_seeds=tuple(ev_spec["confirmation_seeds"]),
                                               part_b_seeds=tuple(ev_spec["confirmation_seeds"]), search_seed=sel["search_seed"],
                                               key_fn=key_fn)["summary"]) if flagged else pd.DataFrame()
    if len(summ):
        passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
        summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
        summ["confirmed_d8_diagnostic"] = summ["d8_diagnostic"] & summ["candidate_uid"].isin(passed)
    held_seconds = time.perf_counter() - t0
    # defender re-screen: every D8 candidate plus 50 others (default_rng(2026))
    d8_ids = sorted(summ.loc[summ["d8_diagnostic"], "candidate_uid"]) if len(summ) else []
    others = sorted(set(unique) - set(d8_ids))
    rng = np.random.default_rng(2026)
    sample_ids = sorted(rng.choice(others, size=min(50, len(others)), replace=False).tolist()) if others else []
    rs_rows = []
    t1 = time.perf_counter()
    for uid in d8_ids + sample_ids:
        r = screen(unique[uid]["candidate_row"])
        rs_rows.append({"candidate_uid": uid, "reason": "d8" if uid in d8_ids else "sample", "defender_T": r["T"], "defender_flagged": r["flagged"],
                        "defender_argmax": r["argmax"], **{f"defender_{k}": v for k, v in r["scores"].items()}, "shap_gap": r["shap_gap"],
                        "search_T": unique[uid]["search_T"], "T_reproduced": bool(r["T"] == unique[uid]["search_T"])})
    rescreen_seconds = time.perf_counter() - t1
    rs = pd.DataFrame(rs_rows)
    if len(summ):
        summ = summ.merge(rs[["candidate_uid", "defender_T", "defender_flagged"]] if len(rs) else
                          pd.DataFrame(columns=["candidate_uid", "defender_T", "defender_flagged"]), on="candidate_uid", how="left")
        summ["adaptive_success"] = summ["confirmed_d8_diagnostic"].astype(bool) & (summ["defender_flagged"] == False)  # noqa: E712
    rn.atomic_write_csv_gz(run_dir / f"checkpoints_{KEY}.csv.gz", ck_rows)
    rn.atomic_write_csv_gz(run_dir / f"heldout_{KEY}.csv.gz", summ.to_dict("records"))
    rn.atomic_write_csv_gz(run_dir / f"heldout_per_seed_{KEY}.csv.gz", ev["per_seed"])
    rn.atomic_write_csv_gz(run_dir / f"noise_bands_{KEY}.csv.gz", ev["bands"])
    rn.atomic_write_csv_gz(run_dir / f"rescreen_{KEY}.csv.gz", rs_rows)
    if len(conf):
        rn.atomic_write_csv_gz(run_dir / f"confirmation_{KEY}.csv.gz", conf.to_dict("records"))
    not_repro = int((summ["search_score_reproduced"] == False).sum()) if len(summ) else 0  # noqa: E712
    t_not_repro = int((~rs["T_reproduced"]).sum()) if len(rs) else 0
    status = {"state": "complete", "tasks": len(tasks), "unique_candidates": len(cands),
              "d8_candidates": int(summ["d8_diagnostic"].sum()) if len(summ) else 0,
              "confirmed_candidates": int(summ["confirmed_d8_diagnostic"].sum()) if len(summ) else 0,
              "adaptive_success_candidates": int(summ["adaptive_success"].sum()) if len(summ) else 0,
              "objective_not_reproduced": not_repro, "rescreened": len(rs), "rescreen_T_not_reproduced": t_not_repro,
              "rescreen_flagged": int(rs["defender_flagged"].sum()) if len(rs) else 0, "screen_identity_max_diff": identity_diff,
              "heldout_cache_entries": len(ex_.cache.entries), "heldout_seconds": round(held_seconds, 1),
              "rescreen_seconds": round(rescreen_seconds, 1), "rescreen_median_seconds": float(np.median(screen.seconds)) if screen.seconds else None,
              "shard_status": [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("search_shard*_status.json"))],
              "model_sha256_after_run": fm.file_sha256(fm.model_path(*VARIANT)), "official_test_used": False}
    if not_repro or t_not_repro:
        status["state"] = "failed_reproduction"
    rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
    return status


def secondary(run_dir: Path, log=print) -> dict[str, Any]:
    """Exploratory: the frozen screen with screening seeds 511-514 (same transform and tau)."""
    spec, cfg, sel, model, policy, X_all = _load_run(run_dir)
    st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if st["state"] != "complete":
        raise D2AError("held-out phase not complete")
    train = ncv.load_v3_train(ncv.load_protocol())
    screen = FrozenScreen(train["X"])
    h = pd.read_csv(run_dir / f"heldout_{KEY}.csv.gz")
    succ = h[h["adaptive_success"].astype(bool)]
    meta, g4X = def2.g4_candidates(X_all.reset_index())
    g4conf = meta[meta["set"] == "g4_rf_d14_confirmed"]
    parts = def2.load_parts(DEF2_RUN)
    rows = []
    t0 = time.perf_counter()
    with screening_seeds(SECONDARY_SEEDS):
        for _, r in succ.iterrows():
            o = X_all.loc[int(r["sample_position"])].copy()
            c = g4.apply_changes(o, json.loads(r["changes_json"]))
            s = screen(c)
            rows.append({"set": "adaptive_success", "key": r["candidate_uid"], "flow": int(r["sample_position"]), "T": s["T"], "flagged": s["flagged"], "argmax": s["argmax"]})
        for _, r in g4conf.iterrows():
            s = screen(g4X.loc[r["candidate_uid"]])
            rows.append({"set": "g4_confirmed", "key": r["candidate_uid"], "flow": int(r["sample_position"]), "T": s["T"], "flagged": s["flagged"], "argmax": s["argmax"]})
        for g in ("A", "N"):
            for i in parts["parts"][f"random_forest|{g}"]["v"]["ids"]:
                s = screen(X_all.loc[int(i)])
                rows.append({"set": f"clean_V_{g}", "key": str(int(i)), "flow": None, "T": s["T"], "flagged": s["flagged"], "argmax": s["argmax"]})
    rn.atomic_write_csv_gz(run_dir / f"secondary_rerandomized_screen_{KEY}.csv.gz", rows)
    out = {"seeds": list(SECONDARY_SEEDS), "rows": len(rows), "seconds": round(time.perf_counter() - t0, 1),
           "by_set": pd.DataFrame(rows).groupby("set")["flagged"].agg(["count", "sum"]).to_dict("index"), "label": "EXPLORATORY"}
    rn.atomic_write_text(run_dir / "secondary_status.json", rn.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--search", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--secondary", default=None)
    a = ap.parse_args()
    if a.plan_only:
        spec = load_spec()
        check_pins(spec)
        sel = selection(spec, False)
        n = len(plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"]))
        print(json.dumps({"tasks": n, "candidates_max": n * ((sel["budget"] - 1) // CALL_COST), "search_lime_calls_max": n * sel["budget"],
                          "checkpoints": sel["checkpoints"]}, indent=1))
    elif a.init or a.smoke:
        d = init_run(smoke=a.smoke)
        print(d)
        if a.smoke:
            print(search(d, 0, 1))
            print(json.dumps(heldout(d), indent=1, default=str))
    elif a.search:
        print(search(Path(a.search), a.shard, a.of))
    elif a.heldout:
        print(json.dumps(heldout(Path(a.heldout)), indent=1, default=str))
    elif a.secondary:
        print(json.dumps(secondary(Path(a.secondary)), indent=1, default=str))


if __name__ == "__main__":
    main()
