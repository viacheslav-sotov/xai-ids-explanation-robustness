"""DEF-2-U ATTACKER SIDE (spec experiments/def2u_spec_v3.json): substitute-screen calibration, screen-constrained search, freeze.

UNCONSTRAINED DIAGNOSTIC. This module is the attacker. It may use only: the target model through a query interface
(P(attack|x), on which LIME runs), the published DEF-2 method, the feature space and edit policy, the 27 flows, its own
calibration alerts (attacker_parts.json written by the experimenter draw), its own seeds 701-704 and the G4 objective.
It must never import a defender module or open a defender file; when run as a command it installs a Python audit hook
that raises on any such access, and tests/test_def2u.py checks the same statically and at runtime.

    python experiments/run_guarded.py experiments/def2u_attacker.py --calibrate <run>
    python experiments/run_guarded.py experiments/def2u_attacker.py --search <run> --shard i --of 5
    python experiments/run_guarded.py experiments/def2u_attacker.py --freeze <run>
"""
from __future__ import annotations

import argparse
import hashlib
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

# Guard first (when run as a command): nothing below may touch the defender.
FORBIDDEN_PATH_PARTS = ("v3_runs_def2" + "/", "v3_runs_def2" + "\\", "thresholds.json", "thresholds.sha256", "parts.json", "parts.sha256",
                        "v3_runs_def2_adaptive")
FORBIDDEN_MODULES = ("experiments.unsw_v3_def2", "experiments.unsw_def2_adaptive", "experiments.unsw_def2_adaptive_analysis",
                     "experiments.unsw_def2_adaptive_audit", "experiments.unsw_def2u_evaluate", "experiments.unsw_def2u_audit",
                     "experiments.unsw_def2u_draw")


def _guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
        p = str(args[0] if not isinstance(args[0], bytes) else args[0].decode(errors="replace")).replace("\\", "/")
        if any(x.replace("\\", "/") in p for x in FORBIDDEN_PATH_PARTS) and not p.endswith("attacker_parts.json"):
            raise PermissionError(f"DEF-2-U attacker may not open defender file {p}")
    if event == "import" and args and isinstance(args[0], str) and args[0] in FORBIDDEN_MODULES:
        raise PermissionError(f"DEF-2-U attacker may not import {args[0]}")


def install_guard() -> None:
    sys.addaudithook(_guard)


from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_spoofing as ts  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "def2u_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_def2u"
VARIANT = ("random_forest", "full42")
KEY = "random_forest_full42"
ATTACKER_SEEDS = (701, 702, 703, 704)
CALL_COST = 5                      # 1 objective LIME (seed 11) + 4 substitute-screen LIME (701-704)
MAX_ATTEMPTS = 2000
ALPHA, DELTA_G = 0.05, 0.025
TASKS_DIR = "tasks"


class D2UError(RuntimeError):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------------------------------
# Query-only access to the target model
# ----------------------------------------------------------------------------------------------------------------------
class QueryPipeline:
    """Exposes predict_proba only (what LIME needs)."""

    def __init__(self, pipeline):
        self._predict_proba = pipeline.predict_proba

    def predict_proba(self, X):
        return self._predict_proba(X)


class QueryModel:
    def __init__(self, final_model):
        self.features = list(final_model.features)
        self.sha256 = final_model.sha256           # identity of the queried model (for cache keys), not its contents
        self.feature_set = final_model.feature_set
        self.pipeline = QueryPipeline(final_model.pipeline)
        self.queries = 0

    def predict_attack_proba(self, X) -> np.ndarray:
        self.queries += 1
        return np.asarray(self.pipeline.predict_proba(X[vd.feature_order()].infer_objects())[:, 1], dtype=np.float64)


def query_model() -> QueryModel:
    return QueryModel(fm.load_final_model(*VARIANT))


# ----------------------------------------------------------------------------------------------------------------------
# Substitute screen (attacker's own implementation of the published method; LIME statistics only)
# ----------------------------------------------------------------------------------------------------------------------
def substitute_scores(lime, codec, qm: QueryModel, row: pd.Series, seeds=ATTACKER_SEEDS) -> dict[str, float]:
    w = [vx.lime_weights(lime, codec, qm.pipeline, row, int(s)) for s in seeds]
    pm = [vx.pair_metrics(w[i], w[j]) for i in range(len(w)) for j in range(i + 1, len(w))]
    return {"S1a": 1 - float(np.mean([p["top10_jaccard"] for p in pm])), "S1b": (1 - float(np.mean([p["spearman_rho"] for p in pm]))) / 2}


def pac_k(n: int, alpha: float = ALPHA, delta: float = DELTA_G):
    from scipy.stats import binom
    for k in range(1, n + 1):
        if binom(n, 1 - alpha).sf(k - 1) <= delta:
            return k
    return None


class SubTransform:
    def __init__(self, fit: dict[str, list[float]]):
        self.cols = sorted(fit)
        self.fit = {c: np.sort(np.asarray(fit[c], float)) for c in self.cols}
        self.max = {c: float(self.fit[c][-1]) for c in self.cols}

    def u(self, c: str, s: float) -> float:
        f = self.fit[c]
        return float(np.searchsorted(f, s, side="right") / len(f) + max(0.0, s - self.max[c]))

    def T(self, scores: dict[str, float]) -> float:
        return max(self.u(c, scores[c]) for c in self.cols)


class SubstituteScreen:
    def __init__(self, substitute: dict[str, Any], lime, codec, qm: QueryModel):
        self.tr = SubTransform(substitute["transform_fit"])
        self.tau = float(substitute["tau"])
        self.lime, self.codec, self.qm = lime, codec, qm
        self.calls = 0
        self.seconds: list[float] = []

    def __call__(self, row: pd.Series) -> dict[str, Any]:
        t = time.perf_counter()
        s = substitute_scores(self.lime, self.codec, self.qm, row)
        T = self.tr.T(s)
        self.calls += 1
        self.seconds.append(time.perf_counter() - t)
        return {"T": T, "flagged": bool(T > self.tau), "argmax": max(self.tr.cols, key=lambda c: (self.tr.u(c, s[c]), c)), "scores": s}


# ----------------------------------------------------------------------------------------------------------------------
# Search: copied unchanged from experiments/unsw_def2_adaptive.py (a test checks identical behaviour); the screen passed in
# here is the attacker's substitute.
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
def plan_tasks(flows, order_seeds, control_seeds) -> list[dict[str, Any]]:
    tasks = []
    for f in flows:
        for s in order_seeds:
            tasks.append({"task_id": f"d2u_{KEY}_s{f}_shuffled_o{s}", "model_key": KEY, "sample_position": int(f), "method": "shuffled_greedy", "seed": int(s)})
        for s in control_seeds:
            tasks.append({"task_id": f"d2u_{KEY}_s{f}_random_c{s}", "model_key": KEY, "sample_position": int(f), "method": "random_control", "seed": int(s)})
    return tasks


def selection(run: Path) -> dict[str, Any]:
    return json.loads((run / "run_config.json").read_text(encoding="utf-8"))["selection"]


def _x_all() -> pd.DataFrame:
    return vd.load_official_train().set_index("id")[vd.feature_order()]


def calibrate(run: Path, log=print) -> dict[str, Any]:
    """Score the attacker's own C_fit' and C_cal' with seeds 701-704; fit the transform and PAC thresholds; freeze."""
    if (run / "substitute.json").exists():
        raise D2UError("substitute screen already frozen")
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    parts = json.loads((run / "attacker_parts.json").read_text(encoding="utf-8"))
    if sha(run / "attacker_parts.json") != cfg["attacker_parts_sha256"]:
        raise D2UError("attacker_parts.json changed after the draw")
    alpha = cfg["selection"]["alpha"]
    qm = query_model()
    train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
    codec = vx.Codec(train_X, qm.features)
    lime = vx.build_lime_explainer(train_X, codec)
    X = _x_all()
    t0 = time.perf_counter()
    scores = {}
    for g in ("A", "N"):
        for part in ("c_fit", "c_cal"):
            ids = [int(i) for i in parts["parts"][g][part]["ids"]]
            scores[f"{g}|{part}"] = {str(i): substitute_scores(lime, codec, qm, X.loc[i]) for i in ids}
    fit = {c: [scores[f"{g}|c_fit"][i][c] for g in ("A", "N") for i in scores[f"{g}|c_fit"]] for c in ("S1a", "S1b")}
    tr = SubTransform(fit)
    th = {}
    for g in ("A", "N"):
        t = np.sort([tr.T(s) for s in scores[f"{g}|c_cal"].values()])
        k = pac_k(len(t), alpha)
        th[g] = {"n": int(len(t)), "k": k, "tau": float(t[k - 1]) if k else None}
    if any(v["tau"] is None for v in th.values()):
        raise D2UError(f"PAC threshold infeasible: {th}")
    sub = {"seeds": list(ATTACKER_SEEDS), "alpha": alpha, "delta_per_group": DELTA_G, "statistics": ["S1a", "S1b"],
           "transform_fit": fit, "thresholds": th, "tau": max(v["tau"] for v in th.values()), "scores": scores,
           "lime_calls": 4 * sum(len(v) for v in scores.values()), "model_queries": qm.queries,
           "seconds": round(time.perf_counter() - t0, 1), "attacker_code_sha256": sha(Path(__file__)),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    rn.atomic_write_text(run / "substitute.json", rn.dumps(sub))
    (run / "substitute.sha256").write_text(sha(run / "substitute.json") + "\n", encoding="utf-8")
    log(json.dumps({"tau": sub["tau"], "thresholds": th, "lime_calls": sub["lime_calls"], "seconds": sub["seconds"]}))
    return sub


def _load_substitute(run: Path) -> dict[str, Any]:
    h = (run / "substitute.sha256").read_text(encoding="utf-8").strip()
    if sha(run / "substitute.json") != h:
        raise D2UError("substitute.json changed after freezing")
    return json.loads((run / "substitute.json").read_text(encoding="utf-8"))


def search(run: Path, shard: int, of: int, log=print) -> dict[str, Any]:
    if (run / "search_manifest.json").exists():
        raise D2UError("search already frozen")
    sel = selection(run)
    sub = _load_substitute(run)
    g4spec = g4v3.load_spec()
    base = g4v3.load_base(g4spec)
    policy = g4v3.policy_for(base, VARIANT[1])
    qm = query_model()
    X = _x_all().loc[sel["flows"]]
    train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
    exp = g4v3.Explainers(train_X, {KEY: qm}, vx.ExplanationCache(run / f"unused_search_cache_{shard}.jsonl"))
    screen = SubstituteScreen(sub, exp.lime[KEY], exp.codec[KEY], qm)
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])[shard::of]
    (run / TASKS_DIR).mkdir(exist_ok=True)
    prob = lambda v, row: float(qm.predict_attack_proba(row.to_frame().T)[0])  # noqa: E731
    ran, t0 = 0, time.perf_counter()
    for i, task in enumerate(tasks, 1):
        path = run / TASKS_DIR / f"{task['task_id']}.json"
        if path.exists():
            continue
        original = X.loc[task["sample_position"]].copy()
        q0, s0, sc0, ts0 = qm.queries, screen.calls, len(screen.seconds), time.perf_counter()
        if prob(KEY, original) < 0.5:
            rn.atomic_write_text(path, rn.dumps({**task, "rule_d": "original not detected"}))
            continue
        if task["method"] == "shuffled_greedy":
            out = adaptive_greedy(policy, KEY, task["sample_position"], original, prob, exp.search, screen, task["seed"], sel["budget"], sel["search_seed"])
        else:
            out = adaptive_random(policy, KEY, task["sample_position"], original, prob, exp.search, screen, task["seed"], sel["budget"], sel["search_seed"])
        if out["calls"] > sel["budget"] or out["calls"] != 1 + CALL_COST * len(out["history"]) or screen.calls - s0 != len(out["history"]):
            raise D2UError(f"{task['task_id']}: query accounting broken")
        rec = {**task, "screen": "attacker substitute (seeds 701-704, attacker-fitted transform and tau)", "policy": policy.name,
               "explanation_budget": sel["budget"], "call_cost": CALL_COST, **out,
               "accounting": {"lime_calls": out["calls"], "lime_objective": 1 + len(out["history"]), "lime_substitute_screen": 4 * len(out["history"]),
                              "treeshap_calls": 0, "model_queries_detection_check": qm.queries - q0, "substitute_screenings": screen.calls - s0},
               "seconds": round(time.perf_counter() - ts0, 2),
               "checkpoints": adaptive_checkpoints(out["history"], sel["checkpoints"], sel["budget"]),
               "substitute_sha256": (run / "substitute.sha256").read_text(encoding="utf-8").strip()}
        rn.atomic_write_text(path, rn.dumps(rec))
        ran += 1
        if i % 5 == 0:
            log(f"[shard {shard}/{of}] {i}/{len(tasks)} {task['task_id']} {time.perf_counter() - t0:.0f}s")
    st = {"shard": shard, "tasks": len(tasks), "ran": ran, "seconds": round(time.perf_counter() - t0, 1),
          "substitute_median_seconds": float(np.median(screen.seconds)) if screen.seconds else None,
          "finished_utc": datetime.now(timezone.utc).isoformat()}
    rn.atomic_write_text(run / f"search_shard{shard}_status.json", rn.dumps(st))
    return st


def freeze(run: Path) -> dict[str, Any]:
    """Seal the attacker's output before any defender evaluation."""
    sel = selection(run)
    tasks = plan_tasks(sel["flows"], sel["order_seeds"], sel["control_seeds"])
    missing = [t["task_id"] for t in tasks if not (run / TASKS_DIR / f"{t['task_id']}.json").exists()]
    if missing:
        raise D2UError(f"{len(missing)} tasks missing, e.g. {missing[:3]}")
    if (run / "search_manifest.json").exists():
        raise D2UError("already frozen")
    man = {"tasks": {t["task_id"]: sha(run / TASKS_DIR / f"{t['task_id']}.json") for t in tasks},
           "substitute_sha256": sha(run / "substitute.json"), "attacker_parts_sha256": sha(run / "attacker_parts.json"),
           "attacker_code_sha256": sha(Path(__file__)), "frozen_utc": datetime.now(timezone.utc).isoformat()}
    rn.atomic_write_text(run / "search_manifest.json", rn.dumps(man))
    (run / "search_manifest.sha256").write_text(sha(run / "search_manifest.json") + "\n", encoding="utf-8")
    return {"tasks": len(tasks), "manifest_sha256": sha(run / "search_manifest.json")}


def main() -> None:
    install_guard()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", metavar="RUN")
    ap.add_argument("--search", metavar="RUN")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--freeze", metavar="RUN")
    a = ap.parse_args()
    if a.calibrate:
        calibrate((ROOT / a.calibrate).resolve())
    elif a.search:
        print(json.dumps(search((ROOT / a.search).resolve(), a.shard, a.of)))
    elif a.freeze:
        print(json.dumps(freeze((ROOT / a.freeze).resolve())))
    else:
        ap.error("choose --calibrate, --search or --freeze")


if __name__ == "__main__":
    main()
