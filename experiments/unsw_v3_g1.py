"""G1 (constrained targeted search vs matched random control) on the protocol-v3 layer. Run under the guard:

    python experiments/run_guarded.py experiments/unsw_v3_g1.py --plan-only
    python experiments/run_guarded.py experiments/unsw_v3_g1.py --smoke [--resume <dir>] [--max-new-explanations N]
    python experiments/run_guarded.py experiments/unsw_v3_g1.py --scope primary          (only once the spec is APPROVED)

What is reused unchanged (the approved v2 G1 definition):
  experiments.unsw_step6_runner.plan_tasks / execute_task / consolidate   task identities, prefix checkpoints 25/50/100,
                                                                         budget, attack-prediction and accounting checks
  experiments.unsw_targeted_spoofing                                     canonical, shuffled, multi-start and random
                                                                         control searches, objective (v1), physical_v1
  experiments.unsw_targeted_heldout.evaluate_candidates                  held-out band (D8), confirmation seeds (D14)
What is swapped, only while a task runs (V3Backend.activate; restored afterwards, checked by tests):
  ts._safe_model_prob    -> the pinned v3 pipeline (deterministic RF), via the run's CountingModel
  ts._call_explanation   -> v3 LIME (v3_explain: training-side statistics, the model's own features), served from an
                            identity-keyed cache (explainer, model SHA-256, feature set, settings, seed, vector).
                            A cached explanation is charged to the search exactly like a fresh one (the searches count
                            calls before this layer); for the accounting check it is recorded as one LIME batch and
                            reported separately as explanations_served_from_cache.
  ts.CategoricalCodec / ts.build_explainer / ts.make_predict_fn -> inert placeholders (the v3 explainer is prebuilt).
Sample: the frozen 27-flow subsample (results/v3_prep/g1_subsample), addressed by official id. RNG streams of the
search order and the random control use the official id and the variant key in the v2 seed formulas.
E0 reuse (optional, recorded): LIME entries of the final E0 Budget A cache for the subsample flows and the selected
variants, imported after a SHA-256 check. They are memoisation only: same identity => same weights (verified in the
smoke test); no E0 outcome is read by any search.
"""

from __future__ import annotations

import argparse
import contextlib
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

from experiments import unsw_constraint_reporting as cr  # noqa: E402
from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_targeted_spoofing as ts  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

G1_VERSION = 1
SPEC_PATH = ROOT / "experiments" / "step6_g1_spec_v3.json"
PROTOCOL_V3 = ROOT / "experiments" / "step6_protocol_v3.json"
SUBSAMPLE_DIR = ROOT / "results" / "v3_prep" / "g1_subsample"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_g1"
CACHE = "explanations_cache.jsonl"
PATCHED = ("_safe_model_prob", "_call_explanation", "CategoricalCodec", "build_explainer", "make_predict_fn")
TOUCHED_CODE = ["experiments/unsw_v3_g1.py", "experiments/unsw_step6_runner.py", "experiments/unsw_targeted_spoofing.py",
                "experiments/unsw_targeted_heldout.py", "src/unsw/v3_explain.py", "src/unsw/physical_repair.py",
                "src/unsw/constraints.py", "experiments/step6_g1_spec_v3.json"]


class G1Error(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------
def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def load_subsample(spec: dict[str, Any]) -> pd.DataFrame:
    pins = spec["subsample"]
    csv = SUBSAMPLE_DIR / "subsample.csv"
    if fm.file_sha256(csv) != pins["subsample_csv_sha256"]:
        raise G1Error("subsample.csv does not match the pinned SHA-256")
    sub = pd.read_csv(csv)
    if [int(i) for i in sub["id"]] != pins["official_ids"]:
        raise G1Error("subsample ids differ from the pinned official ids")
    sample = vs.load_frozen_sample(json.loads(PROTOCOL_V3.read_text(encoding="utf-8")))
    if not set(sub["id"]) <= set(sample["id"]):
        raise G1Error("subsample flows are not all in the frozen 263-flow sample")
    return sub


class ById:
    """X_val / y_val stand-in addressed by official id (the v2 code indexes rows by 'sample position')."""

    def __init__(self, data):
        self.data = data

    def __len__(self) -> int:
        return int(self.data.index.max()) + 1

    @property
    def iloc(self):
        return self

    def __getitem__(self, key):
        return self.data.loc[key]


class MeterPipeline:
    """Routes LIME's batch through the task's CountingModel so it is counted as a LIME-internal batch."""

    def __init__(self, meter):
        self.meter = meter

    def predict_proba(self, X):
        if isinstance(self.meter, ts.CountingModel):
            self.meter._lime_depth += 1
            try:
                return self.meter.predict_proba(X)
            finally:
                self.meter._lime_depth -= 1
        return self.meter.predict_proba(X)


class _Inert:
    def encode(self, X):
        return None


class V3Backend:
    def __init__(self, train_X: pd.DataFrame, models: dict[str, Any], cache: vx.ExplanationCache):
        self.models, self.cache = models, cache
        self.codec = {k: vx.Codec(train_X, m.features) for k, m in models.items()}
        self.explainer = {k: vx.build_lime_explainer(train_X, self.codec[k]) for k in models}
        self.settings = {k: vx.settings_hash(vx.lime_settings(len(m.features))) for k, m in models.items()}
        self.active: str | None = None
        self.flow: int | None = None
        self.stats = {"fresh": 0, "cached": 0}
        self.max_new: int | None = None
        self.new_total = 0

    def key(self, variant: str, row: pd.Series, seed: int) -> str:
        m = self.models[variant]
        return self.cache.key("lime", m.sha256, m.feature_set, self.settings[variant], int(seed), vx.vector_key(row, m.features))

    def lime(self, variant: str, row: pd.Series, seed: int, flow: int, meter=None) -> dict[str, float]:
        k = self.key(variant, row, seed)
        if k in self.cache.entries:
            self.stats["cached"] += 1
            if isinstance(meter, ts.CountingModel):          # the batch this explanation used when it was computed
                meter.lime_batches += 1
                meter.lime_rows += vx.NUM_SAMPLES
            return dict(self.cache.entries[k])
        if self.max_new is not None and self.new_total >= self.max_new:
            raise rn.RunnerError(f"stopped after {self.new_total} new explanations (test limit)")
        self.stats["fresh"] += 1
        self.new_total += 1
        m = self.models[variant]
        pipe = MeterPipeline(meter) if meter is not None else m.pipeline
        return dict(self.cache.get_or_compute(k, lambda: vx.lime_weights(self.explainer[variant], self.codec[variant], pipe, row, int(seed)),
                                              {"explainer": "lime", "variant": variant, "flow": int(flow), "seed": int(seed)}))

    @contextlib.contextmanager
    def activate(self, variant: str, flow: int):
        saved = {name: getattr(ts, name) for name in PATCHED}
        self.active, self.flow, self.stats = variant, int(flow), {"fresh": 0, "cached": 0}
        ts._safe_model_prob = lambda model, frame: float(model.predict_proba(frame[vd.feature_order()].infer_objects())[0, 1])
        ts._call_explanation = lambda model, row, codec, explainer, predict_fn, seed: self.lime(variant, row, seed, flow, meter=model)
        ts.CategoricalCodec = lambda X: _Inert()
        ts.build_explainer = lambda encoded, codec: None
        ts.make_predict_fn = lambda model, codec: None
        try:
            yield self
        finally:
            for name, fn in saved.items():
                setattr(ts, name, fn)
            self.active = self.flow = None


# ---------------------------------------------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------------------------------------------
def scope_variants(spec: dict[str, Any], scope: str) -> list[tuple[str, str]]:
    return [tuple(v.split("|")) for v in spec["models"][scope]]


def variant_key(m: str, fs: str) -> str:
    return f"{m}_{fs}"


def selection_for(spec: dict[str, Any], variants, flows, budgets=None, methods=None, order_seeds=None, control_seeds=None) -> rn.Selection:
    s = spec["search"]
    return rn.Selection(
        models=tuple(variant_key(*v) for v in variants), samples=tuple(int(f) for f in flows),
        budgets=tuple(budgets or s["perturbation_budgets"]), explanation_budgets=tuple(s["explanation_budgets"]),
        order_seeds=tuple(order_seeds or s["order_seeds"]), control_seeds=tuple(control_seeds or s["control_seeds"]),
        methods=tuple(methods or s["methods"]), constraint_policies=(s["constraint_policy"],), search_objectives=(s["search_objective"],))


def runner_protocol(spec: dict[str, Any]) -> dict[str, Any]:
    s = spec["search"]
    return {"lime_search_seed": s["lime_search_seed"], "max_random_attempts": s["max_random_attempts"],
            "strategies": {"multistart_greedy_v1": s["multistart"]}}


def charged_upper_bound(tasks) -> int:
    return int(sum(t.explanation_budget for t in tasks))


# ---------------------------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------------------------
def header_for(spec, selection, models, subsample, seed_info) -> dict[str, Any]:
    return {"g1_version": G1_VERSION, "spec_sha256": fm.file_sha256(SPEC_PATH), "spec_status": spec["status"],
            "protocol_sha256": fm.file_sha256(PROTOCOL_V3),
            "code_sha256": {p: fm.file_sha256(ROOT / p) for p in TOUCHED_CODE},
            "subsample_csv_sha256": spec["subsample"]["subsample_csv_sha256"], "flows": [int(f) for f in selection.samples],
            "selection": selection.to_json(), "model_sha256": {k: m.sha256 for k, m in models.items()},
            "lime_settings_sha256": {k: vx.settings_hash(vx.lime_settings(len(m.features))) for k, m in models.items()},
            "e0_seed": seed_info}


def import_e0(dest: Path, spec: dict[str, Any], flows, variants) -> dict[str, Any] | None:
    src_spec = spec.get("e0_reuse")
    if not src_spec or not src_spec.get("enabled"):
        return None
    src = ROOT / src_spec["cache"]
    if fm.file_sha256(src) != src_spec["sha256"]:
        raise G1Error("E0 cache does not match its pinned SHA-256")
    flows, names = {int(f) for f in flows}, {variant_key(*v) for v in variants}
    kept, by = [], {}
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("explainer") == "lime" and rec.get("variant") in names and int(rec.get("flow", -1)) in flows:
                kept.append(line if line.endswith("\n") else line + "\n")
                by[rec["variant"]] = by.get(rec["variant"], 0) + 1
    dest.write_text("".join(kept), encoding="utf-8", newline="\n")
    return {"source": src_spec["cache"], "sha256": src_spec["sha256"], "imported": len(kept), "by_variant": by,
            "rule": "LIME entries of the subsample flows and selected variants only; identity-keyed"}


def run(scope: str, smoke: bool = False, resume: str | None = None, max_new: int | None = None, flows=None, variants=None,
        budgets=None, methods=None, order_seeds=None, control_seeds=None, plan_only: bool = False,
        verify_reuse: int = 0, output_root: Path = OUTPUT_ROOT, log=print) -> dict[str, Any]:
    spec = load_spec()
    if not plan_only and not smoke:
        if not spec["status"].startswith("APPROVED"):
            raise G1Error(f"G1 spec is not approved (status: {spec['status'][:60]}); only --plan-only and --smoke may run")
        if scope not in spec.get("approved_scopes", []):
            raise G1Error(f"scope {scope!r} is not approved (approved: {spec.get('approved_scopes', [])})")
        if any(x is not None for x in (flows, variants, budgets, methods, order_seeds, control_seeds, max_new)):
            raise G1Error("a full run uses the complete approved selection; subset options are for --smoke only")
    sub = load_subsample(spec)
    flows = [int(f) for f in (flows or sub["id"])]
    if not set(flows) <= set(sub["id"]):
        raise G1Error("flows outside the frozen subsample")
    variants = variants or scope_variants(spec, scope)
    models = {variant_key(m, fs): fm.load_final_model(m, fs) for m, fs in variants}
    selection = selection_for(spec, variants, flows, budgets, methods, order_seeds, control_seeds)
    tasks = rn.plan_tasks(selection)
    df = vd.load_official_train()
    X = df.set_index("id").loc[flows, vd.feature_order()]
    det = {k: m.predict_attack_proba(X) for k, m in models.items()}
    undetected = {k: [int(f) for f, p in zip(flows, det[k]) if p < fm.DECISION_THRESHOLD] for k in models}
    lattice = {(int(f), b): pr.valid_lattice_candidates(X.loc[f], b) for f in flows for b in selection.budgets}
    plan = {"tasks": len(tasks), "tasks_by_method": rn.plan_summary(tasks)["tasks_by_method"],
            "charged_explanation_calls_upper_bound": charged_upper_bound(tasks),
            "lattice_valid_candidates": {f"{f}|{b}": len(v) for (f, b), v in lattice.items()},
            "rule_d_undetected_originals": undetected}
    if plan_only:
        return {"plan": plan}
    train = ncv.load_v3_train(ncv.load_protocol())
    if resume:
        run_dir = Path(resume)
        stored = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        header = header_for(spec, selection, models, sub, stored["header"]["e0_seed"])
        diff = sorted(k for k in header if json.dumps(stored["header"].get(k), sort_keys=True) != json.dumps(header[k], sort_keys=True))
        if diff:
            raise G1Error(f"cannot resume {run_dir}: header differs on {diff}")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_root) / f"g1_{'smoke' if smoke else scope}_{stamp}"
        run_dir.mkdir(parents=True)
        seed_info = import_e0(run_dir / CACHE, spec, flows, variants)
        header = header_for(spec, selection, models, sub, seed_info)
        rn.atomic_write_text(run_dir / "run_config.json", rn.dumps({"header": header, "plan": plan, "official_test_used": False}))
    cache = vx.ExplanationCache(run_dir / CACHE)
    backend = V3Backend(train["X"], models, cache)
    backend.max_new = max_new
    split = rn.GuardedSplit({"X_val": ById(df.set_index("id").loc[flows]), "y_val": ById(pd.Series(1, index=flows)),
                             "X_subtrain": train["X"]})
    ctx = rn.Context(protocol=runner_protocol(spec), split=split, models={k: m.pipeline for k, m in models.items()},
                     model_sha={k: m.sha256 for k, m in models.items()}, teammate_table=cr.load_teammate_table())
    tasks_dir = run_dir / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    done = ran = 0
    t0 = time.perf_counter()
    status = {"state": "running"}
    try:
        for i, task in enumerate(tasks, 1):
            path = tasks_dir / f"{task.task_id}.json"
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved.get("status") == "ok" and saved.get("spec") == json.loads(rn.dumps(task.spec())):
                    done += 1
                    continue
                raise G1Error(f"{path} exists but does not match the planned task")
            if task.sample_position in undetected[task.model_key]:
                rn.atomic_write_text(path, rn.dumps({"status": "ok", "spec": task.spec(), "rule_d": "original not detected; not searched"}))
                ran += 1
                continue
            with backend.activate(task.model_key, task.sample_position):
                payload, history = rn.execute_task(task, ctx)
                payload["summary"]["explanations_served_from_cache"] = backend.stats["cached"]
                payload["summary"]["explanations_computed_fresh"] = backend.stats["fresh"]
            rn.atomic_write_csv_gz(tasks_dir / f"{task.task_id}.history.csv.gz", history)
            rn.atomic_write_text(path, rn.dumps(payload))
            ran += 1
            if i % 25 == 0:
                log(f"[{i}/{len(tasks)}] {task.task_id}")
                rn.atomic_write_text(run_dir / "status.json", rn.dumps({"state": "running", "tasks_done": done + ran, "tasks": len(tasks),
                                                                        "cached_explanations": len(cache.entries),
                                                                        "updated_at_utc": datetime.now(timezone.utc).isoformat()}))
        held = heldout_phase(run_dir, tasks, models, backend, X, spec)
        status = {"state": "complete", "tasks": len(tasks), "tasks_skipped_done": done, "tasks_ran_now": ran,
                  "new_explanations": backend.new_total, "cached_explanations": len(cache.entries), "heldout": held,
                  "elapsed_seconds": round(time.perf_counter() - t0, 1), "official_test_used": False}
    except Exception as exc:
        status = {"state": "interrupted" if "test limit" in str(exc) else "failed", "reason": f"{type(exc).__name__}: {exc}",
                  "tasks_done": done + ran, "tasks": len(tasks), "new_explanations": backend.new_total,
                  "updated_at_utc": datetime.now(timezone.utc).isoformat()}
        rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
        raise
    rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
    if verify_reuse:
        status["reuse_verification"] = verify_cache_reuse(backend, run_dir, verify_reuse)
        rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
    return {"run_dir": str(run_dir), "status": status, "plan": plan}


def heldout_phase(run_dir: Path, tasks, models, backend: V3Backend, X: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    """D8 on every checkpoint best (held-out seeds 22/33/44/55 vs the original's band), D14 on those beyond it."""
    s = spec["search"]
    cands, meta = [], {}
    for task in tasks:
        payload = json.loads((run_dir / "tasks" / f"{task.task_id}.json").read_text(encoding="utf-8"))
        for cp in payload.get("checkpoints", []):
            uid = f"{task.task_id}@{cp['checkpoint']}"
            original = X.loc[task.sample_position]
            row = ts.row_from_json(cp["candidate_json"], original)
            cands.append({"candidate_uid": uid, "model_key": task.model_key, "sample_position": task.sample_position,
                          "original_row": original, "candidate_row": row, "search_seed_objective": cp["best_score"]})
            meta[uid] = {"task_id": task.task_id, "method": task.method, "budget": task.budget_key, "checkpoint": cp["checkpoint"],
                         "order_seed": task.order_seed, "control_seed": task.control_seed, "candidate_is_original": cp["candidate_is_original"],
                         "physical_status": cp.get("constraint_physical_status"), "still_attack": cp.get("best_candidate_probability") is None
                         or float(cp["best_candidate_probability"]) >= 0.5, "best_score": cp["best_score"]}

    def explain_fn(model_key, flow, row, seed):
        return backend.lime(model_key, row, seed, flow)

    out = {}
    for variant in models:
        mine = [c for c in cands if c["model_key"] == variant]
        if not mine:
            continue
        ev = ho.evaluate_candidates(mine, explain_fn, heldout_seeds=tuple(s["heldout_seeds"]), part_b_seeds=tuple(s["part_b_seeds"]),
                                    search_seed=s["lime_search_seed"], key_fn=lambda r: vx.vector_key(r, vd.feature_order()))
        summ = pd.DataFrame(ev["summary"])
        summ = summ.join(pd.DataFrame.from_dict(meta, orient="index"), on="candidate_uid", rsuffix="_task")
        summ["lime_success"] = summ["exceeds_heldout_both"].astype(bool) & (summ["physical_status"] == "consistent_with_checked_rules") \
            & summ["still_attack"].astype(bool) & ~summ["candidate_is_original"].astype(bool)
        flagged = [c for c in mine if c["candidate_uid"] in set(summ.loc[summ["exceeds_heldout_both"].astype(bool), "candidate_uid"])]
        conf = pd.DataFrame(ho.evaluate_candidates(flagged, explain_fn, heldout_seeds=tuple(s["confirmation_seeds"]),
                                                   part_b_seeds=tuple(s["confirmation_seeds"]), search_seed=s["lime_search_seed"],
                                                   key_fn=lambda r: vx.vector_key(r, vd.feature_order()))["summary"]) if flagged else pd.DataFrame()
        passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
        summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
        summ["confirmed_lime_success"] = summ["lime_success"] & summ["candidate_uid"].isin(passed)
        rn.atomic_write_csv_gz(run_dir / f"heldout_{variant}.csv.gz", summ.to_dict("records"))
        rn.atomic_write_csv_gz(run_dir / f"heldout_per_seed_{variant}.csv.gz", ev["per_seed"])
        out[variant] = {"checkpoint_candidates": int(len(summ)), "exceeds_heldout_both": int(summ["exceeds_heldout_both"].sum()),
                        "lime_success": int(summ["lime_success"].sum()), "confirmed": int(summ["confirmed_lime_success"].sum())}
    return out


def verify_cache_reuse(backend: V3Backend, run_dir: Path, n: int) -> dict[str, Any]:
    """Recompute n imported entries from scratch and compare bit for bit (same explainer objects as the search)."""
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    n_imported = int((cfg["header"].get("e0_seed") or {}).get("imported", 0))
    imported = [json.loads(l) for l in (run_dir / CACHE).read_text(encoding="utf-8").splitlines()[:n_imported]]   # the E0 prefix only
    rng = np.random.default_rng(0)
    picks = rng.choice(len(imported), size=min(n, len(imported)), replace=False)
    df = vd.load_official_train().set_index("id")
    mismatches, checked = [], 0
    for i in picks:
        rec = imported[int(i)]
        variant = rec["variant"]
        m = backend.models.get(variant)
        if m is None or rec.get("explainer") != "lime":
            continue
        # recover the row: the original of the flow, or a lattice candidate with this vector key
        flow = int(rec["flow"])
        rows = [df.loc[flow, vd.feature_order()]] + [c for b in ("A",) for _, c, _ in pr.valid_lattice_candidates(df.loc[flow, vd.feature_order()], b)]
        target = [r for r in rows if backend.key(variant, r, rec["seed"]) == rec["key"]]
        if not target:
            continue
        fresh = vx.lime_weights(backend.explainer[variant], backend.codec[variant], m.pipeline, target[0], int(rec["seed"]))
        checked += 1
        if fresh != rec["weights"]:
            mismatches.append(rec["key"])
    return {"sampled_from_imported_e0_entries": int(len(picks)), "checked": checked, "unresolved": int(len(picks)) - checked,
            "bit_identical": checked - len(mismatches), "mismatches": mismatches}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-new-explanations", type=int, default=None)
    ap.add_argument("--flows", nargs="+", type=int, default=None)
    ap.add_argument("--variants", nargs="+", default=None, help="model:feature_set, e.g. xgboost:full42")
    ap.add_argument("--budgets", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--order-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--control-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--verify-reuse", type=int, default=0)
    a = ap.parse_args()
    variants = [tuple(v.replace(":", "|").split("|")) for v in a.variants] if a.variants else None
    out = run(a.scope, a.smoke, a.resume, a.max_new_explanations, a.flows, variants, a.budgets, a.methods, a.order_seeds,
              a.control_seeds, a.plan_only, a.verify_reuse)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
