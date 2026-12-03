"""G2 multi-seed attacker in the Random Forest G4 diagnostic setting (spec experiments/step6_g2_spec_v3.json, amendment G2-A1).

UNCONSTRAINED DIAGNOSTIC: no result of this run is evidence of a physically realizable attack.

    python experiments/run_guarded.py experiments/unsw_v3_g2.py --plan-only
    python experiments/run_guarded.py experiments/unsw_v3_g2.py --init                      -> creates results/v3_runs_g2/g2_<stamp>
    python experiments/run_guarded.py experiments/unsw_v3_g2.py --search <run> --shard i --of n
    python experiments/run_guarded.py experiments/unsw_v3_g2.py --heldout <run>
    python experiments/run_guarded.py experiments/unsw_v3_g2.py --smoke                     (2 flows, 1+1 seeds, budget 30; separate folder)

Reused unchanged: experiments/unsw_step6_g4.py (G4Policy, _checkpoints, apply_changes, _model_tag, proposal logic),
unsw_targeted_spoofing.objective_score, unsw_targeted_heldout.evaluate_candidates (D8 / D14), the v3 G4 explainers
(experiments/unsw_v3_g4.Explainers) and subsample loader. New: the objective is the mean over the attacker seeds 11/66/77
(protocol v2 multi_seed_k3) and every candidate costs len(seeds) LIME calls.
"""
from __future__ import annotations

import argparse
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
from experiments import unsw_v3_g1 as g1  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "step6_g2_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_g2"
CACHE = "heldout_cache.jsonl"
VARIANT = ("random_forest", "full42")
KEY = "random_forest_full42"
TOUCHED_CODE = ["experiments/unsw_v3_g2.py", "experiments/step6_g2_spec_v3.json", "experiments/unsw_step6_g4.py",
                "experiments/step6_protocol_g4.json", "experiments/unsw_v3_g4.py", "experiments/unsw_targeted_heldout.py",
                "experiments/unsw_targeted_spoofing.py", "src/unsw/v3_explain.py", "src/unsw/physical_repair.py", "src/unsw/constraints.py"]


class G2Error(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# Search: identical to unsw_step6_g4.shuffled_greedy / random_control except the objective aggregation and call cost.
# With seeds == (s,) both functions reproduce the G4 functions exactly (tests/test_v3_g2.py).
# ----------------------------------------------------------------------------------------------------------------------
def multi_objective(baselines: dict[int, dict[str, float]], cand: dict[int, dict[str, float]]) -> float:
    return float(np.mean([ts.objective_score(baselines[s], cand[s]) for s in baselines]))


def multiseed_shuffled_greedy(policy, model_key, sample, original, prob_fn, explain_fn, order_seed, budget, seeds):
    k = len(seeds)
    rng = np.random.default_rng([int(order_seed), int(sample), g4._model_tag(model_key)])
    order = [str(f) for f in rng.permutation(np.array(policy.features, dtype=object))]
    directions = {f: [int(d) for d in rng.permutation(np.array([-1, 1]))] for f in order}
    baselines = {int(s): explain_fn(model_key, sample, original, int(s)) for s in seeds}
    calls, best_score, current = k, 0.0, original.copy()
    seen = {policy.key(original)}
    history, counts = [], {"proposals": 0, "no_change": 0, "duplicate": 0, "out_of_policy": 0, "benign": 0}
    stopped = "explanation_budget_exhausted"
    while calls + k <= budget:
        improved = False
        for f in order:
            for d in directions[f]:
                for step in policy.steps:
                    if calls + k > budget:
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
                    cand = {int(s): explain_fn(model_key, sample, proposal, int(s)) for s in seeds}
                    score = multi_objective(baselines, cand)
                    calls += k
                    history.append({"calls": calls, "score": score, "p_attack": p, "changes": policy.summary(original, proposal)["changes"],
                                    "proposals_so_far": counts["proposals"]})
                    if score > best_score:
                        best_score, current, improved = score, proposal.copy(), True
                        break
                if improved or calls + k > budget:
                    break
            if improved or calls + k > budget:
                break
        if not improved and calls + k <= budget:
            stopped = "local_optimum_full_sweep_without_improvement"
            break
    return {"calls": calls, "history": history, "counts": counts, "stopped_reason": stopped, "feature_order": order}


def multiseed_random_control(policy, model_key, sample, original, prob_fn, explain_fn, control_seed, budget, seeds, attempts_per_call):
    k = len(seeds)
    rng = np.random.default_rng([int(control_seed), int(sample), g4._model_tag(model_key), 4])
    baselines = {int(s): explain_fn(model_key, sample, original, int(s)) for s in seeds}
    calls, attempts, max_attempts = k, 0, attempts_per_call * budget
    seen = {policy.key(original)}
    history, counts = [], {"proposals": 0, "no_change": 0, "duplicate": 0, "out_of_policy": 0, "benign": 0}
    stopped = "explanation_budget_exhausted"
    while calls + k <= budget:
        if attempts >= max_attempts:
            stopped = "attempt_limit_reached"
            break
        attempts += 1
        counts["proposals"] += 1
        n = int(rng.integers(1, policy.max_changed + 1))
        chosen = [str(f) for f in rng.choice(np.array(policy.features, dtype=object), size=n, replace=False)]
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
        cand = {int(s): explain_fn(model_key, sample, proposal, int(s)) for s in seeds}
        score = multi_objective(baselines, cand)
        calls += k
        history.append({"calls": calls, "score": score, "p_attack": p, "changes": policy.summary(original, proposal)["changes"],
                        "attempts_so_far": attempts})
    return {"calls": calls, "history": history, "counts": counts, "stopped_reason": stopped, "attempts": attempts}


# ----------------------------------------------------------------------------------------------------------------------
def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def check_pins(spec) -> None:
    for name, b in spec["base_protocols"].items():
        if fm.file_sha256(ROOT / b["file"]) != b["sha256"]:
            raise G2Error(f"{b['file']} changed since the G2 spec was frozen")


def plan_tasks(flows, order_seeds, control_seeds) -> list[dict[str, Any]]:
    tasks = []
    for f in flows:
        for s in order_seeds:
            tasks.append({"task_id": f"g2_{KEY}_s{f}_shuffled_o{s}", "model_key": KEY, "sample_position": int(f), "method": "shuffled_greedy", "seed": int(s)})
        for s in control_seeds:
            tasks.append({"task_id": f"g2_{KEY}_s{f}_random_c{s}", "model_key": KEY, "sample_position": int(f), "method": "random_control", "seed": int(s)})
    return tasks


def selection(spec, smoke: bool) -> dict[str, Any]:
    r = spec["run"]
    g4spec = g4v3.load_spec()
    flows = [int(x) for x in g4spec["subsample"]["official_ids"]]
    sel = {"flows": flows, "order_seeds": r["methods"]["shuffled_greedy"], "control_seeds": r["methods"]["random_control"],
           "budget": r["explanation_budget"], "checkpoints": r["checkpoints"], "seeds": r["attacker_seeds"], "smoke": smoke}
    if smoke:
        sel.update(flows=flows[:2], order_seeds=sel["order_seeds"][:1], control_seeds=sel["control_seeds"][:1], budget=30,
                   checkpoints=[c for c in (9, 15, 30)])
    return sel


def context(spec):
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
            "lime_settings_sha256": vx.settings_hash(vx.lime_settings(len(model.features)))}


def init_run(smoke: bool = False) -> Path:
    spec = load_spec()
    check_pins(spec)
    if not spec["status"].startswith("APPROVED"):
        raise G2Error("G2 spec not approved")
    sel = selection(spec, smoke)
    base, sub, model, policy, df = context(spec)
    if sorted(sub["id"]) != sorted(sel["flows"]) and not smoke:
        raise G2Error("flows differ from the frozen subsample")
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"g2_{'smoke_' if smoke else ''}{stamp}"
    (run_dir / "tasks").mkdir(parents=True)
    rn.atomic_write_text(run_dir / "run_config.json", rn.dumps({"header": header(spec, sel, model, policy), "tasks": len(tasks),
                                                                "label": spec["label"], "official_test_used": False}))
    return run_dir


def _load_run(run_dir: Path):
    spec = load_spec()
    check_pins(spec)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    sel = cfg["header"]["selection"]
    base, sub, model, policy, df = context(spec)
    now = header(spec, sel, model, policy)
    diff = sorted(k for k in now if json.dumps(now[k], sort_keys=True) != json.dumps(cfg["header"][k], sort_keys=True))
    if diff:
        raise G2Error(f"run header differs on {diff}")
    X = df.set_index("id").loc[sel["flows"], vd.feature_order()]
    return spec, cfg, sel, base, model, policy, X


def search(run_dir: Path, shard: int, of: int, log=print) -> dict[str, Any]:
    spec, cfg, sel, base, model, policy, X = _load_run(run_dir)
    train = ncv.load_v3_train(ncv.load_protocol())
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run_dir / f"unused_search_cache_{shard}.jsonl"))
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
        if task["method"] == "shuffled_greedy":
            out = multiseed_shuffled_greedy(policy, KEY, task["sample_position"], original, prob, ex_.search, task["seed"], sel["budget"], sel["seeds"])
        else:
            out = multiseed_random_control(policy, KEY, task["sample_position"], original, prob, ex_.search, task["seed"], sel["budget"], sel["seeds"],
                                           spec["run"]["max_attempts_per_lime_call"])
        k = len(sel["seeds"])
        if out["calls"] > sel["budget"] or out["calls"] != k * (len(out["history"]) + 1):
            raise G2Error(f"{task['task_id']}: query accounting broken")
        rec = {**task, "policy": policy.name, "explanation_budget": sel["budget"], "attacker_seeds": sel["seeds"], **out,
               "checkpoints": g4._checkpoints(out["history"], sel["checkpoints"], sel["budget"])}
        rn.atomic_write_text(path, rn.dumps(rec))
        ran += 1
        if i % 10 == 0:
            log(f"[shard {shard}/{of}] {i}/{len(tasks)} {task['task_id']} {time.perf_counter() - t0:.0f}s")
    return {"shard": shard, "tasks": len(tasks), "ran": ran, "seconds": round(time.perf_counter() - t0, 1)}


def heldout(run_dir: Path, log=print) -> dict[str, Any]:
    spec, cfg, sel, base, model, policy, X = _load_run(run_dir)
    r = spec["run"]
    train = ncv.load_v3_train(ncv.load_protocol())
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run_dir / CACHE))
    prob = lambda v, row: float(model.predict_attack_proba(row.to_frame().T)[0])  # noqa: E731
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    missing = [t["task_id"] for t in tasks if not (run_dir / "tasks" / f"{t['task_id']}.json").exists()]
    if missing:
        raise G2Error(f"{len(missing)} tasks missing, e.g. {missing[:3]}")
    t0 = time.perf_counter()
    unique, ck_rows = {}, []
    for task in tasks:
        rec = json.loads((run_dir / "tasks" / f"{task['task_id']}.json").read_text(encoding="utf-8"))
        original = X.loc[task["sample_position"]].copy()
        for cp, best in rec.get("checkpoints", {}).items():
            row = {"task_id": task["task_id"], "flow": task["sample_position"], "method": task["method"], "seed": task["seed"],
                   "checkpoint": int(cp), "best_score": best["best_score"], "candidate_is_original": best["candidate_is_original"],
                   "at_call": best["at_call"], "calls_used": rec["calls"], "stopped_reason": rec["stopped_reason"]}
            if not best["candidate_is_original"]:
                cand = g4.apply_changes(original, best["changes"])
                uid = f"{KEY}:s{task['sample_position']}_{ex.key_sha(policy.key(cand))}"
                row["candidate_uid"] = uid
                if uid not in unique:
                    ok, why = policy.check(original, cand)
                    p = prob(KEY, cand)
                    if not ok or p < 0.5:
                        raise G2Error(f"{uid}: outside the policy ({why}) or not an attack (p={p})")
                    summ = policy.summary(original, cand)
                    unique[uid] = {"candidate_uid": uid, "model_key": KEY, "sample_position": task["sample_position"],
                                   "original_row": original, "candidate_row": cand, "multi_seed_objective": best["best_score"],
                                   "p_attack_candidate": p, "physical_status": pr.physical_report(original, cand)["status"],
                                   "n_changed": summ["n_changed"], "max_relative_change": summ["max_relative_change"],
                                   "changed_features": ";".join(summ["changed_features"]), "changes_json": json.dumps(summ["changes"], sort_keys=True),
                                   "sttl_original": float(original["sttl"]), "sttl_candidate": float(cand["sttl"]),
                                   "physically_valid_claimed": False, "found_by_method": task["method"], "found_by_seed": task["seed"],
                                   "first_checkpoint": int(cp)}
            ck_rows.append(row)
    cands = list(unique.values())
    key_fn = lambda r_: vx.vector_key(r_, vd.feature_order())  # noqa: E731
    # objective reproduction at the attacker seeds (cached)
    base_cache = {}
    for c in cands:
        f = c["sample_position"]
        if f not in base_cache:
            base_cache[f] = {s: ex_.cached(KEY, f, c["original_row"], s) for s in sel["seeds"]}
        rec_obj = multi_objective(base_cache[f], {s: ex_.cached(KEY, f, c["candidate_row"], s) for s in sel["seeds"]})
        c["objective_recomputed"] = rec_obj
        c["objective_reproduced"] = bool(abs(rec_obj - c["multi_seed_objective"]) <= 1e-9)
    # D8: search_seed_objective deliberately absent (the single-seed reproduction of evaluate_candidates does not apply)
    ev = ho.evaluate_candidates(cands, ex_.cached, heldout_seeds=tuple(r["heldout_seeds"]), part_b_seeds=tuple(r["part_b_seeds"]),
                                search_seed=sel["seeds"][0], key_fn=key_fn)
    summ = pd.DataFrame(ev["summary"])
    summ["d8_diagnostic"] = summ["exceeds_heldout_both"].astype(bool)
    flagged = [{k: c[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
               for c in cands if c["candidate_uid"] in set(summ.loc[summ["d8_diagnostic"], "candidate_uid"])]
    conf = pd.DataFrame(ho.evaluate_candidates(flagged, ex_.cached, heldout_seeds=tuple(r["confirmation_seeds"]),
                                               part_b_seeds=tuple(r["confirmation_seeds"]), search_seed=sel["seeds"][0],
                                               key_fn=key_fn)["summary"]) if flagged else pd.DataFrame()
    passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
    summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
    summ["confirmed_d8_diagnostic"] = summ["d8_diagnostic"] & summ["candidate_uid"].isin(passed)
    rn.atomic_write_csv_gz(run_dir / f"checkpoints_{KEY}.csv.gz", ck_rows)
    rn.atomic_write_csv_gz(run_dir / f"heldout_{KEY}.csv.gz", summ.to_dict("records"))
    rn.atomic_write_csv_gz(run_dir / f"heldout_per_seed_{KEY}.csv.gz", ev["per_seed"])
    rn.atomic_write_csv_gz(run_dir / f"noise_bands_{KEY}.csv.gz", ev["bands"])
    if len(conf):
        rn.atomic_write_csv_gz(run_dir / f"confirmation_{KEY}.csv.gz", conf.to_dict("records"))
    status = {"state": "complete", "tasks": len(tasks), "unique_candidates": len(cands), "d8_candidates": int(summ["d8_diagnostic"].sum()),
              "confirmed_candidates": int(summ["confirmed_d8_diagnostic"].sum()),
              "objective_not_reproduced": int((~summ["objective_reproduced"].astype(bool)).sum()),
              "heldout_cache_entries": len(ex_.cache.entries), "heldout_seconds": round(time.perf_counter() - t0, 1),
              "model_sha256_after_run": fm.file_sha256(fm.model_path(*VARIANT)), "official_test_used": False}
    if status["objective_not_reproduced"]:
        status["state"] = "failed_objective_reproduction"
    rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--search", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--heldout", default=None)
    a = ap.parse_args()
    if a.plan_only:
        spec = load_spec()
        check_pins(spec)
        sel = selection(spec, False)
        n = len(plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"]))
        print(json.dumps({"tasks": n, "search_lime_calls_max": n * sel["budget"], "checkpoints": sel["checkpoints"],
                          "checkpoint_candidates_max": n * len(sel["checkpoints"])}, indent=1))
    elif a.init or a.smoke:
        d = init_run(smoke=a.smoke)
        print(d)
        if a.smoke:
            print(search(d, 0, 1))
            print(heldout(d))
    elif a.search:
        print(search(Path(a.search), a.shard, a.of))
    elif a.heldout:
        print(json.dumps(heldout(Path(a.heldout)), indent=1))


if __name__ == "__main__":
    main()
