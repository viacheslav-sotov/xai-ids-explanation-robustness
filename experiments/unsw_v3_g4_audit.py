"""Integrity and reproducibility audit of a finished G4 v3 run (writes nothing into the run). Run under the guard:

    python experiments/run_guarded.py experiments/unsw_v3_g4_audit.py <G4 run dir> [--recompute]

A1  the task files are exactly the planned 1,620 tasks (no missing, no extra, spec fields equal), none failed
A2  query accounting per task: calls <= budget, calls == scored candidates + 1 (baseline), call indices 2..calls in order;
    the stored checkpoint bests equal g4._checkpoints recomputed from the saved history
A3  search LIME calls summed over tasks == new explanations - held-out cache entries (search explanations never cached)
A4  held-out cache: every line parses, unique keys, entry count equals status.json, SHA-256 recorded
A5  run identity: spec, code, model and subsample hashes recorded at launch equal the current files; model hashes after run
A6  every unique checkpoint best rebuilds to its candidate_uid, is legal under unconstrained_g4_v1 and still an attack
A7  (--recompute) independent recomputation with a fresh, empty explanation cache: every D8 candidate of every variant plus
    a seeded sample of other candidates (and the closest ones to the thresholds); D8, D14 and the metrics must be equal,
    and every fresh explanation must be bit-identical to the run's cached explanation of the same identity
A8  (--recompute) TreeSHAP D11 recomputed for the same candidates (RF, XGBoost); every stored D11 column must be equal
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_exhaustive as ex  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_v3_g1 as g1  # noqa: E402
from experiments import unsw_v3_g4 as v4  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SAMPLE_PER_VARIANT = 40
CLOSEST_PER_VARIANT = 10
COMPARE = ["heldout_top10_jaccard_mean", "heldout_spearman_mean", "heldout_noise_top10_jaccard_min", "exceeds_heldout_both",
           "partb_top10_jaccard_mean", "partb_spearman_mean", "search_seed_objective_recomputed"]
SHAP_COLS = ["shap_gap_orig", "shap_gap_cand", "shap_pair_reliable", "shap_top10_jaccard", "shap_spearman_abs_tieaware", "shap_j_ref",
             "shap_rho_ref", "shap_d11_meets_both", "shap_top1_agreement", "shap_top5_jaccard"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        if pd.isna(a) and pd.isna(b):
            return True
        return float(a) == float(b)
    return bool(a == b) if not (pd.isna(a) and pd.isna(b)) else True


def main() -> None:
    run_dir = Path(sys.argv[1])
    recompute = "--recompute" in sys.argv
    t0 = time.perf_counter()
    spec = v4.load_spec()
    base = v4.load_base(spec)
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    header, plan = cfg["header"], cfg["plan"]
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    sel = header["selection"]
    problems: list[str] = []
    res: dict = {"run": run_dir.as_posix(), "state": status["state"]}

    # A1
    tasks = g4.plan_tasks(base, sel["flows"], sel["variants"], sel["order_seeds"], sel["control_seeds"])
    files = {p.stem: p for p in (run_dir / "tasks").glob("*.json")}
    planned = {t["task_id"]: t for t in tasks}
    recs = {}
    for tid, t in planned.items():
        if tid not in files:
            problems.append(f"A1 missing task {tid}")
            continue
        d = json.loads(files[tid].read_text(encoding="utf-8"))
        if {k: d.get(k) for k in t} != t:
            problems.append(f"A1 spec differs {tid}")
        recs[tid] = d
    extra = sorted(set(files) - set(planned))
    problems += [f"A1 extra file {e}" for e in extra]
    res["A1"] = {"planned": len(planned), "files": len(files), "extra": len(extra), "rule_d": sum(1 for d in recs.values() if "rule_d" in d),
                 "failed_files": len(list((run_dir / "tasks").glob("*.failed.json")))}

    # A2, A3
    bad_acc, bad_cp, total_calls = 0, 0, 0
    for tid, d in recs.items():
        if "rule_d" in d:
            continue
        calls, hist = d["calls"], d["history"]
        total_calls += calls
        if not (calls <= sel["explanation_budget"] and calls == len(hist) + 1 and [h["calls"] for h in hist] == list(range(2, calls + 1))):
            bad_acc += 1
        cps = {str(k): v for k, v in g4._checkpoints(hist, sel["checkpoints"], sel["explanation_budget"]).items()}
        if json.loads(json.dumps(cps)) != d["checkpoints"]:
            bad_cp += 1
    problems += [f"A2 accounting broken in {bad_acc} tasks"] if bad_acc else []
    problems += [f"A2 checkpoint bests not reproduced in {bad_cp} tasks"] if bad_cp else []
    search_fresh = status["new_explanations"] - status["heldout_cache_entries"]
    if total_calls != search_fresh:
        problems.append(f"A3 search calls {total_calls} != fresh search explanations {search_fresh}")
    res["A2"] = {"accounting_broken": bad_acc, "checkpoints_not_reproduced": bad_cp}
    res["A3"] = {"search_calls_total": total_calls, "fresh_search_explanations": search_fresh, "planned_max": plan["search_lime_calls_max"]}

    # A4
    cache_path = run_dir / v4.CACHE
    keys, dropped, run_cache = [], 0, {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            keys.append(rec["key"])
            run_cache[rec["key"]] = rec["weights"]
        except (json.JSONDecodeError, KeyError):
            dropped += 1
    dup = len(keys) - len(set(keys))
    if dropped or dup or len(keys) != status["heldout_cache_entries"]:
        problems.append(f"A4 cache lines {len(keys)} (dropped {dropped}, duplicate keys {dup}) vs status {status['heldout_cache_entries']}")
    res["A4"] = {"lines": len(keys), "dropped": dropped, "duplicate_keys": dup, "sha256": sha(cache_path)}

    # A5
    models = {v: fm.load_final_model(*v4.split_variant(v)) for v in sel["variants"]}
    now = {"spec_sha256": fm.file_sha256(v4.SPEC_PATH), "code_sha256": {p: fm.file_sha256(ROOT / p) for p in v4.TOUCHED_CODE},
           "model_sha256": {k: m.sha256 for k, m in models.items()}}
    diff = [k for k in now if json.dumps(now[k], sort_keys=True) != json.dumps(header[k], sort_keys=True)]
    if diff:
        problems.append(f"A5 identity differs on {diff}")
    if status["model_sha256_after_run"] != header["model_sha256"]:
        problems.append("A5 model hashes changed during the run")
    res["A5"] = {"identity_differs_on": diff, "models_unchanged": status["model_sha256_after_run"] == header["model_sha256"],
                 "official_test_used": status["official_test_used"]}

    # A6
    sub = g1.load_subsample(spec)
    X = vd.load_official_train().set_index("id").loc[sel["flows"], vd.feature_order()]
    policies = {v: v4.policy_for(base, v4.split_variant(v)[1]) for v in sel["variants"]}
    if header.get("policy"):
        stored = {v: p["editable_features"] for v, p in header["policy"].items()}
        if stored != {v: p.features for v, p in policies.items()}:
            problems.append("A6 editable features recorded at launch differ from the policy rule")
    held = {v: pd.read_csv(run_dir / f"heldout_{v}.csv.gz", float_precision="round_trip") for v in sel["variants"]}  # exact float parsing
    rebuilt, bad_uid, bad_legal = {}, 0, 0
    outside = 0
    for v, h in held.items():
        policy = policies[v]
        for t in h.itertuples():
            orig = X.loc[t.sample_position].copy()
            cand = g4.apply_changes(orig, json.loads(t.changes_json))
            if f"{v}:s{t.sample_position}_{ex.key_sha(policy.key(cand))}" != t.candidate_uid:
                bad_uid += 1
            ok, _ = policy.check(orig, cand)
            if not ok or float(models[v].predict_attack_proba(cand.to_frame().T)[0]) < 0.5:
                bad_legal += 1
            outside += int(any(str(cand[f]) != str(orig[f]) for f in vd.feature_order() if f not in policy.features))
            rebuilt[t.candidate_uid] = (orig, cand)
    problems += [f"A6 {bad_uid} candidates do not rebuild to their uid"] if bad_uid else []
    problems += [f"A6 {bad_legal} candidates illegal or benign"] if bad_legal else []
    problems += [f"A6 {outside} candidates change a feature outside the editable set"] if outside else []
    res["A6"] = {"unique_candidates": {v: int(len(h)) for v, h in held.items()}, "uid_not_rebuilt": bad_uid, "illegal_or_benign": bad_legal,
                 "changes_outside_editable_set": outside, "editable_features": {v: len(p.features) for v, p in policies.items()}}

    # A7, A8
    if recompute:
        s = spec["search"]
        train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
        key_fn = lambda r: vx.vector_key(r, vd.feature_order())  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            fresh = v4.Explainers(train_X, models, vx.ExplanationCache(Path(tmp) / "fresh.jsonl"))
            a7, a8 = {}, {}
            for v, h in held.items():
                rng = np.random.default_rng(20261119)
                d8 = h[h["d8_diagnostic"].astype(bool)]
                rest = h[~h["d8_diagnostic"].astype(bool)]
                pick = set(d8["candidate_uid"]) | set(rest["candidate_uid"].iloc[rng.choice(len(rest), min(SAMPLE_PER_VARIANT, len(rest)), replace=False)])
                b = pd.read_csv(run_dir / f"noise_bands_{v}.csv.gz", float_precision="round_trip")
                b = b[b["band"] == "heldout"].set_index("sample_position")
                close = rest.assign(m=np.maximum(rest["heldout_top10_jaccard_mean"] - rest["sample_position"].map(b["top10_jaccard_min"]),
                                                 rest["heldout_spearman_mean"] - rest["sample_position"].map(b["spearman_rho_min"])))
                pick |= set(close.nsmallest(CLOSEST_PER_VARIANT, "m")["candidate_uid"])
                sel_h = h[h["candidate_uid"].isin(pick)].set_index("candidate_uid")
                cands = [{"candidate_uid": u, "model_key": v, "sample_position": int(r.sample_position), "original_row": rebuilt[u][0],
                          "candidate_row": rebuilt[u][1], "search_seed_objective": float(r.search_seed_objective)} for u, r in sel_h.iterrows()]
                ev = pd.DataFrame(ho.evaluate_candidates(cands, fresh.cached, heldout_seeds=tuple(s["heldout_seeds"]),
                                                         part_b_seeds=tuple(s["part_b_seeds"]), search_seed=s["lime_search_seed"],
                                                         key_fn=key_fn)["summary"]).set_index("candidate_uid")
                flagged = [{k: c[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
                           for c in cands if bool(ev.loc[c["candidate_uid"], "exceeds_heldout_both"])]
                conf = pd.DataFrame(ho.evaluate_candidates(flagged, fresh.cached, heldout_seeds=tuple(s["confirmation_seeds"]),
                                                           part_b_seeds=tuple(s["confirmation_seeds"]), search_seed=s["lime_search_seed"],
                                                           key_fn=key_fn)["summary"]).set_index("candidate_uid") if flagged else pd.DataFrame()
                mism = [(u, c) for u in sel_h.index for c in COMPARE if not same(sel_h.loc[u, c], ev.loc[u, c])]
                a7_max = max((abs(float(sel_h.loc[u, c]) - float(ev.loc[u, c])) for u, c in mism), default=0.0)
                d8_fresh = ev["exceeds_heldout_both"].astype(bool)
                conf_fresh = pd.Series(False, index=ev.index)
                if len(conf):
                    conf_fresh.loc[conf.index] = conf["exceeds_heldout_both"].astype(bool)
                flag_mism = int((d8_fresh != sel_h["d8_diagnostic"].astype(bool)).sum() + (conf_fresh != sel_h["confirmed_d8_diagnostic"].astype(bool)).sum())
                a7[v] = {"candidates_recomputed": len(cands), "d8_in_set": int(len(d8)), "metric_mismatches": len(mism), "max_abs_difference": a7_max,
                         "flag_mismatches": flag_mism, "d8_fresh": int(d8_fresh.sum()), "d8_d14_fresh": int(conf_fresh.sum())}
                if mism or flag_mism:
                    problems.append(f"A7 {v}: {len(mism)} metric and {flag_mism} flag mismatches, e.g. {mism[:3]}")
                if v.split("_")[0] in ("random", "xgboost") and "shap_pair_reliable" in h:
                    cs = [{**c, "physical_status": sel_h.loc[c["candidate_uid"], "physical_status"]} for c in cands]
                    d = v4.d11_diagnostic(v, models[v], cs, fresh, X, s, train_X).set_index("candidate_uid")
                    sm = [(u, c) for u in sel_h.index for c in SHAP_COLS if not same(sel_h.loc[u, c], d.loc[u, c])]
                    a8[v] = {"candidates": len(cs), "mismatches": len(sm),
                             "max_abs_difference": max((abs(float(sel_h.loc[u, c]) - float(d.loc[u, c])) for u, c in sm), default=0.0)}
                    if sm:
                        problems.append(f"A8 {v}: {len(sm)} D11 mismatches, e.g. {sm[:3]}")
            fk = fresh.cache.entries
            missing = [k for k in fk if k not in run_cache]
            differ = [k for k in fk if k in run_cache and run_cache[k] != fk[k]]
            if missing or differ:
                problems.append(f"A7 fresh explanations: {len(missing)} not in the run cache, {len(differ)} not bit-identical")
            res["A7"] = {"per_variant": a7, "fresh_explanations": len(fk), "bit_identical": len(fk) - len(missing) - len(differ),
                         "not_in_run_cache": len(missing), "differ": len(differ)}
            res["A8"] = a8
    res["problems"] = problems
    res["ok"] = not problems
    res["audit_seconds"] = round(time.perf_counter() - t0, 1)
    out = run_dir.parent / f"{run_dir.name.replace('g4v3_', 'g4_')}_audit.json"
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=str))
    print(f"written {out}")


if __name__ == "__main__":
    main()
