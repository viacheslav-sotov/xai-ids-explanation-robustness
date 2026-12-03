"""G4 (diagnostic unconstrained upper bound, decision D7) on the protocol-v3 layer. Run under the guard:

    python experiments/run_guarded.py experiments/unsw_v3_g4.py --plan-only
    python experiments/run_guarded.py experiments/unsw_v3_g4.py --smoke [--resume <dir>] [--max-new-explanations N]
    python experiments/run_guarded.py experiments/unsw_v3_g4.py --scope primary          (only once the spec is APPROVED)

Reused UNCHANGED from the original G4 (experiments/unsw_step6_g4.py, protocol step6-g4-diagnostic-1, both pinned by SHA-256):
the unconstrained_g4_v1 policy, shuffled greedy and random control searches, checkpoints, task identities; the objective
(unsw_targeted_spoofing.objective_score); D8 / D14 scoring (unsw_targeted_heldout.evaluate_candidates).
v3 adaptations: pinned v3 models, v3 LIME, the frozen 27-flow subsample addressed by official id. Search explanations are
not cached (as in the original run); held-out / confirmation explanations are cached by identity for resume.
Secondary scope (no_ttl39 models, amendment G4-S1 of Nov 19, 2026): the editable features are the original list restricted to
the features the model reads (32 of 35; the TTL features cannot be edited), so no proposal consists of edits the model ignores.
For full42 models the restriction is the identity and the original policy object is used.
G4 successes are DIAGNOSTIC ONLY and never evidence of a physically realizable network attack.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_exhaustive as ex  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw.v3_pipelines import features_for  # noqa: E402

V3_G4_VERSION = 1
SPEC_PATH = ROOT / "experiments" / "step6_g4_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_g4"
CACHE = "heldout_cache.jsonl"
SECONDARY_AMENDMENT = "G4-S1"   # dated secondary-scope amendment: editable features = original list ∩ the model's features
TOUCHED_CODE = ["experiments/unsw_v3_g4.py", "experiments/unsw_step6_g4.py", "experiments/step6_protocol_g4.json",
                "experiments/unsw_targeted_heldout.py", "experiments/unsw_targeted_spoofing.py", "experiments/unsw_step6_shap.py",
                "src/unsw/v3_explain.py", "src/unsw/physical_repair.py", "src/unsw/constraints.py", "experiments/step6_g4_spec_v3.json"]


class G4v3Error(RuntimeError):
    pass


class Interrupted(RuntimeError):
    pass


def split_variant(key: str) -> tuple[str, str]:
    """Explicit (model, feature set) identity of a variant key such as 'random_forest_no_ttl39' (no string splitting)."""
    hits = [(m, fs) for (m, fs) in fm.STAGE_RUNS if f"{m}_{fs}" == key]
    if len(hits) != 1:
        raise G4v3Error(f"unknown variant {key!r}")
    return hits[0]


def policy_for(base: dict[str, Any], feature_set: str) -> g4.G4Policy:
    """The original unconstrained_g4_v1 policy restricted to the features the model actually reads (amendment G4-S1).
    For full42 the intersection is the complete original list, so the original policy object is returned unchanged."""
    available = set(features_for(feature_set))
    editable = [f for f in base["policy"]["editable_features"] if f in available]
    if editable == list(base["policy"]["editable_features"]):
        return g4.G4Policy(base)
    proto = copy.deepcopy(base)
    proto["policy"]["editable_features"] = editable
    proto["policy"]["name"] = f"{base['policy']['name']}+model_features"
    return g4.G4Policy(proto)


def secondary_amendment(spec: dict[str, Any]) -> dict[str, Any] | None:
    return next((a for a in spec.get("amendments", []) if a.get("id") == SECONDARY_AMENDMENT and a.get("scope") == "secondary"), None)


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def load_base(spec: dict[str, Any]) -> dict[str, Any]:
    if fm.file_sha256(g4.G4_PATH) != spec["base_protocol"]["sha256"]:
        raise G4v3Error("the original G4 protocol changed; it must stay exactly as pinned")
    return g4.load_g4()


class Explainers:
    def __init__(self, train_X: pd.DataFrame, models: dict[str, Any], cache: vx.ExplanationCache):
        self.models, self.cache = models, cache
        self.codec = {k: vx.Codec(train_X, m.features) for k, m in models.items()}
        self.lime = {k: vx.build_lime_explainer(train_X, self.codec[k]) for k in models}
        self.settings = {k: vx.settings_hash(vx.lime_settings(len(m.features))) for k, m in models.items()}
        self.fresh = 0
        self.max_new: int | None = None

    def _count(self):
        if self.max_new is not None and self.fresh >= self.max_new:
            raise Interrupted(f"stopped after {self.fresh} new explanations (test limit)")
        self.fresh += 1

    def search(self, variant: str, sample: int, row: pd.Series, seed: int) -> dict[str, float]:
        """Uncached (original G4 behaviour); every call is charged by the search itself."""
        self._count()
        return vx.lime_weights(self.lime[variant], self.codec[variant], self.models[variant].pipeline, row, int(seed))

    def cached(self, variant: str, sample: int, row: pd.Series, seed: int) -> dict[str, float]:
        m = self.models[variant]
        k = self.cache.key("lime", m.sha256, m.feature_set, self.settings[variant], int(seed), vx.vector_key(row, m.features))
        if k in self.cache.entries:
            return dict(self.cache.entries[k])
        self._count()
        return dict(self.cache.get_or_compute(k, lambda: vx.lime_weights(self.lime[variant], self.codec[variant], m.pipeline, row, int(seed)),
                                              {"explainer": "lime", "variant": variant, "flow": int(sample), "seed": int(seed)}))


def header_for(spec, sel, models, policies=None) -> dict[str, Any]:
    return {"policy": {k: {"name": p.name, "editable_features": p.features} for k, p in (policies or {}).items()},
            "v3_g4_version": V3_G4_VERSION, "spec_sha256": fm.file_sha256(SPEC_PATH), "spec_status": spec["status"],
            "code_sha256": {p: fm.file_sha256(ROOT / p) for p in TOUCHED_CODE}, "selection": sel,
            "subsample_csv_sha256": spec["subsample"]["subsample_csv_sha256"], "model_sha256": {k: m.sha256 for k, m in models.items()},
            "lime_settings_sha256": {k: vx.settings_hash(vx.lime_settings(len(m.features))) for k, m in models.items()}}


def run(scope: str = "primary", smoke: bool = False, resume: str | None = None, max_new: int | None = None, flows=None, variants=None,
        order_seeds=None, control_seeds=None, budget: int | None = None, plan_only: bool = False, with_shap: bool | None = None,
        output_root: Path = OUTPUT_ROOT, log=print) -> dict[str, Any]:
    spec = load_spec()
    if not plan_only and not smoke:
        if not spec["status"].startswith("APPROVED"):
            raise G4v3Error(f"G4 v3 spec is not approved (status: {spec['status'][:60]}); only --plan-only and --smoke may run")
        if scope not in spec.get("approved_scopes", []):
            raise G4v3Error(f"scope {scope!r} is not approved (approved: {spec.get('approved_scopes', [])})")
        if any(x is not None for x in (flows, variants, order_seeds, control_seeds, budget, max_new)):
            raise G4v3Error("a full run uses the complete approved selection; subset options are for --smoke only")
        if scope == "secondary":
            am = secondary_amendment(spec)
            if am is None or not str(am.get("status", "")).startswith("APPROVED"):
                raise G4v3Error(f"the secondary scope needs the approved amendment {SECONDARY_AMENDMENT}")
    base = load_base(spec)
    s = spec["search"]
    sub = g1.load_subsample(spec)
    flows = [int(f) for f in (flows or sub["id"])]
    if not set(flows) <= set(sub["id"]):
        raise G4v3Error("flows outside the frozen subsample")
    variants = variants or [tuple(v.split("|")) for v in spec["models"]["primary" if scope == "primary" else "secondary_extension"]]
    keys = [f"{m}_{fs}" for m, fs in variants]
    variant_ids = {f"{m}_{fs}": (m, fs) for m, fs in variants}
    policies = {k: policy_for(base, fs) for k, (m, fs) in variant_ids.items()}
    for k, (m, fs) in variant_ids.items():
        if not set(policies[k].features) <= set(features_for(fs)):
            raise G4v3Error(f"{k}: the editable features include features the model does not read")
    if scope == "secondary" and not plan_only and not smoke:
        am = secondary_amendment(spec)
        for k in keys:
            if policies[k].features != am["editable_features"] or len(policies[k].features) != am["n_editable"]:
                raise G4v3Error(f"{k}: editable features differ from amendment {SECONDARY_AMENDMENT}")
    sel = {"flows": flows, "variants": keys, "order_seeds": [int(x) for x in (order_seeds or s["order_seeds"])],
           "control_seeds": [int(x) for x in (control_seeds or s["control_seeds"])], "explanation_budget": int(budget or s["explanation_budget"]),
           "with_shap": bool(spec.get("with_treeshap_d11", False) if with_shap is None else with_shap)}
    if not set(sel["order_seeds"]) <= set(s["order_seeds"]) or not set(sel["control_seeds"]) <= set(s["control_seeds"]) \
            or not 1 < sel["explanation_budget"] <= s["explanation_budget"]:
        raise G4v3Error("the selection must be a subset of the spec")
    sel["checkpoints"] = sorted({c for c in s["checkpoints"] if c <= sel["explanation_budget"]} | {sel["explanation_budget"]})
    tasks = g4.plan_tasks(base, flows, keys, sel["order_seeds"], sel["control_seeds"])
    plan = {"tasks": len(tasks), "search_lime_calls_max": len(tasks) * sel["explanation_budget"],
            "checkpoint_candidates_max": len(tasks) * len(sel["checkpoints"]),
            "heldout_lime_calls_max": (len(tasks) * len(sel["checkpoints"]) + len(flows) * len(keys)) * 5,
            "confirmation_lime_calls_max": (len(tasks) * len(sel["checkpoints"]) + len(flows) * len(keys)) * 4}
    if plan_only:
        return {"plan": plan, "selection": sel, "policy": {k: {"name": p.name, "n_editable": len(p.features)} for k, p in policies.items()}}
    models = {f"{m}_{fs}": fm.load_final_model(m, fs) for m, fs in variants}
    df = vd.load_official_train()
    X = df.set_index("id").loc[flows, vd.feature_order()]
    train = ncv.load_v3_train(ncv.load_protocol())
    header = header_for(spec, sel, models, policies)
    if resume:
        run_dir = Path(resume)
        stored = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["header"]
        diff = sorted(k for k in header if json.dumps(stored.get(k), sort_keys=True) != json.dumps(header[k], sort_keys=True))
        if diff:
            raise G4v3Error(f"cannot resume {run_dir}: header differs on {diff}")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_root) / f"g4v3_{'smoke' if smoke else scope}_{stamp}"
        run_dir.mkdir(parents=True)
        rn.atomic_write_text(run_dir / "run_config.json", rn.dumps({"header": header, "plan": plan, "interpretation": spec["interpretation"],
                                                                    "official_test_used": False}))
    (run_dir / "tasks").mkdir(exist_ok=True)
    ex_ = Explainers(train["X"], models, vx.ExplanationCache(run_dir / CACHE))
    ex_.max_new = max_new

    def prob_fn(variant: str, row: pd.Series) -> float:
        return float(models[variant].predict_attack_proba(row.to_frame().T)[0])

    t0, done, ran = time.perf_counter(), 0, 0
    try:
        for i, task in enumerate(tasks, 1):
            path = run_dir / "tasks" / f"{task['task_id']}.json"
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if {k: saved.get(k) for k in task} != task or saved.get("explanation_budget") != sel["explanation_budget"]:
                    raise G4v3Error(f"{path} exists but does not match the planned task")
                done += 1
                continue
            original = X.loc[task["sample_position"]].copy()
            policy = policies[task["model_key"]]
            if prob_fn(task["model_key"], original) < 0.5:
                rn.atomic_write_text(path, rn.dumps({**task, "explanation_budget": sel["explanation_budget"], "rule_d": "original not detected"}))
                continue
            if task["method"] == "shuffled_greedy":
                out = g4.shuffled_greedy(policy, task["model_key"], task["sample_position"], original, prob_fn, ex_.search,
                                         task["seed"], sel["explanation_budget"], s["lime_search_seed"])
            else:
                out = g4.random_control(policy, task["model_key"], task["sample_position"], original, prob_fn, ex_.search,
                                        task["seed"], sel["explanation_budget"], s["lime_search_seed"], s["max_attempts_per_lime_call"])
            if out["calls"] > sel["explanation_budget"] or out["calls"] != len(out["history"]) + 1:
                raise G4v3Error(f"{task['task_id']}: query accounting broken ({out['calls']} calls, {len(out['history'])} scored)")
            rec = {**task, "policy": policy.name, "explanation_budget": sel["explanation_budget"], **out,
                   "checkpoints": g4._checkpoints(out["history"], sel["checkpoints"], sel["explanation_budget"])}
            rn.atomic_write_text(path, rn.dumps(rec))
            ran += 1
            if i % 20 == 0:
                log(f"[{i}/{len(tasks)}] {task['task_id']}")
                rn.atomic_write_text(run_dir / "status.json", rn.dumps({"state": "running", "tasks_done": done + ran, "tasks": len(tasks),
                                                                        "new_explanations": ex_.fresh, "updated_at_utc": datetime.now(timezone.utc).isoformat()}))
        held = heldout_phase(run_dir, tasks, models, ex_, X, policies, prob_fn, spec, sel, train["X"])
        status = {"state": "complete", "tasks": len(tasks), "tasks_skipped_done": done, "tasks_ran_now": ran, "new_explanations": ex_.fresh,
                  "heldout_cache_entries": len(ex_.cache.entries), "heldout": held, "elapsed_seconds": round(time.perf_counter() - t0, 1),
                  "model_sha256_after_run": {k: fm.file_sha256(fm.model_path(*variant_ids[k])) for k in models}, "official_test_used": False}
    except Exception as exc:
        status = {"state": "interrupted" if isinstance(exc, Interrupted) else "failed", "reason": f"{type(exc).__name__}: {exc}",
                  "tasks_done": done + ran, "tasks": len(tasks), "new_explanations": ex_.fresh, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
        rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
        raise
    rn.atomic_write_text(run_dir / "status.json", rn.dumps(status))
    return {"run_dir": str(run_dir), "status": status, "plan": plan}


def heldout_phase(run_dir, tasks, models, ex_, X, policies, prob_fn, spec, sel, train_X) -> dict[str, Any]:
    s = spec["search"]
    key_fn = lambda r: vx.vector_key(r, vd.feature_order())  # noqa: E731
    out = {}
    for variant in models:
        policy = policies[variant]
        unique, ck_rows = {}, []
        for task in [t for t in tasks if t["model_key"] == variant]:
            rec = json.loads((run_dir / "tasks" / f"{task['task_id']}.json").read_text(encoding="utf-8"))
            original = X.loc[task["sample_position"]].copy()
            for cp, best in rec.get("checkpoints", {}).items():
                row = {"task_id": task["task_id"], "variant": variant, "flow": task["sample_position"], "method": task["method"],
                       "seed": task["seed"], "checkpoint": int(cp), "best_score": best["best_score"], "candidate_is_original": best["candidate_is_original"],
                       "calls_used": rec["calls"], "stopped_reason": rec["stopped_reason"]}
                if not best["candidate_is_original"]:
                    cand = g4.apply_changes(original, best["changes"])
                    if any(str(cand[f]) != str(original[f]) for f in vd.feature_order() if f not in policy.features):
                        raise G4v3Error(f"{task['task_id']}: checkpoint best changes a feature outside the editable set")
                    uid = f"{variant}:s{task['sample_position']}_{ex.key_sha(policy.key(cand))}"
                    row["candidate_uid"] = uid
                    if uid not in unique:
                        ok, why = policy.check(original, cand)
                        p = prob_fn(variant, cand)
                        if not ok or p < 0.5:
                            raise G4v3Error(f"{uid}: checkpoint best outside the policy ({why}) or not an attack (p={p})")
                        phys = pr.physical_report(original, cand)
                        summ = policy.summary(original, cand)
                        unique[uid] = {"candidate_uid": uid, "model_key": variant, "sample_position": task["sample_position"],
                                       "original_row": original, "candidate_row": cand, "search_seed_objective": best["best_score"],
                                       "p_attack_candidate": p, "physical_status": phys["status"], "n_changed": summ["n_changed"],
                                       "max_relative_change": summ["max_relative_change"], "changed_features": ";".join(summ["changed_features"]),
                                       "changes_json": json.dumps(summ["changes"], sort_keys=True), "physically_valid_claimed": False,
                                       "found_by_method": task["method"], "found_by_seed": task["seed"], "first_checkpoint": int(cp)}
                ck_rows.append(row)
        cands = list(unique.values())
        ev = ho.evaluate_candidates(cands, ex_.cached, heldout_seeds=tuple(s["heldout_seeds"]), part_b_seeds=tuple(s["part_b_seeds"]),
                                    search_seed=s["lime_search_seed"], key_fn=key_fn) if cands else {"summary": [], "per_seed": [], "bands": []}
        summ = pd.DataFrame(ev["summary"])
        flagged = []
        if len(summ):
            summ["d8_diagnostic"] = summ["exceeds_heldout_both"].astype(bool)
            flagged = [{k: c[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
                       for c in cands if c["candidate_uid"] in set(summ.loc[summ["d8_diagnostic"], "candidate_uid"])]
        conf = pd.DataFrame(ho.evaluate_candidates(flagged, ex_.cached, heldout_seeds=tuple(s["confirmation_seeds"]),
                                                   part_b_seeds=tuple(s["confirmation_seeds"]), search_seed=s["lime_search_seed"],
                                                   key_fn=key_fn)["summary"]) if flagged else pd.DataFrame()
        if len(summ):
            passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
            summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
            summ["confirmed_d8_diagnostic"] = summ["d8_diagnostic"] & summ["candidate_uid"].isin(passed)
            if sel["with_shap"] and variant.split("_")[0] in ("random", "xgboost"):
                summ = summ.merge(d11_diagnostic(variant, models[variant], cands, ex_, X, s, train_X), on="candidate_uid", how="left")
        rn.atomic_write_csv_gz(run_dir / f"checkpoints_{variant}.csv.gz", ck_rows)
        rn.atomic_write_csv_gz(run_dir / f"heldout_{variant}.csv.gz", summ.to_dict("records"))
        rn.atomic_write_csv_gz(run_dir / f"heldout_per_seed_{variant}.csv.gz", ev["per_seed"])
        rn.atomic_write_csv_gz(run_dir / f"noise_bands_{variant}.csv.gz", ev["bands"])
        ck = pd.DataFrame(ck_rows)
        cs = set(summ.loc[summ["confirmed_d8_diagnostic"], "candidate_uid"]) if len(summ) else set()
        out[variant] = {"checkpoint_rows": int(len(ck)), "unique_candidates": len(cands),
                        "d8_diagnostic_candidates": int(summ["d8_diagnostic"].sum()) if len(summ) else 0,
                        "confirmed_candidates": len(cs),
                        "flows_with_confirmed": int(ck.loc[ck["candidate_uid"].isin(cs), "flow"].nunique()) if "candidate_uid" in ck else 0,
                        "objective_not_reproduced": int((summ["search_score_reproduced"] == False).sum()) if len(summ) else 0,  # noqa: E712
                        "physical_status": summ["physical_status"].value_counts().to_dict() if len(summ) else {}}
    return out


def d11_diagnostic(variant, m, cands, ex_, X, s, train_X) -> pd.DataFrame:
    """TreeSHAP D11 measures (DIAGNOSTIC, separate from D8) with v3-A1 numerical reliability."""
    from experiments import unsw_step6_shap as sh
    mk = split_variant(variant)[0]
    tex, kind = vx.build_tree_explainer(mk, m.pipeline, vx.shap_background(train_X, m.pipeline))
    rows, refs = [], {}
    for c in cands:
        f = c["sample_position"]
        if f not in refs:
            (so,), (go,) = vx.shap_weights(mk, m.pipeline, tex, kind, X.loc[[f]], m.features, return_gaps=True, on_excess="flag")
            lime_o = {seed: ex_.cached(variant, f, X.loc[f], seed) for seed in s["heldout_seeds"]}
            refs[f] = (so, go, sh.d11_reference(so, lime_o, s["heldout_seeds"]))
        so, go, ref = refs[f]
        (sc,), (gc,) = vx.shap_weights(mk, m.pipeline, tex, kind, c["candidate_row"].to_frame().T.infer_objects(), m.features,
                                       return_gaps=True, on_excess="flag")
        met = sh.shap_pair(so, sc)
        flags = sh.d11_flags(met, ref, True, c["physical_status"])
        rows.append({"candidate_uid": c["candidate_uid"], "shap_output_kind": kind, "shap_gap_orig": go, "shap_gap_cand": gc,
                     "shap_pair_reliable": bool(go <= vx.ADDITIVITY_TOL and gc <= vx.ADDITIVITY_TOL),
                     **{f"shap_{k}": v for k, v in met.items()}, "shap_j_ref": ref["j_ref"], "shap_rho_ref": ref["rho_ref"],
                     "shap_d11_meets_both": flags["d11_meets_both"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-new-explanations", type=int, default=None)
    ap.add_argument("--flows", nargs="+", type=int, default=None)
    ap.add_argument("--variants", nargs="+", default=None, help="model:feature_set")
    ap.add_argument("--order-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--control-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--with-shap", action="store_true", default=None)
    a = ap.parse_args()
    variants = [tuple(v.replace(":", "|").split("|")) for v in a.variants] if a.variants else None
    out = run(a.scope, a.smoke, a.resume, a.max_new_explanations, a.flows, variants, a.order_seeds, a.control_seeds, a.budget,
              a.plan_only, a.with_shap)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
