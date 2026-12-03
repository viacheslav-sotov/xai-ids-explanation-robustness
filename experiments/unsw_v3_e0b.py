"""E0 Budget B (spec experiments/e0b_spec_v3.json): preflight, sharded execution and merge.

    python experiments/run_guarded.py experiments/unsw_v3_e0b.py --preflight-check                 (writes results/v3_runs_e0b/preflight_<stamp>/)
    python experiments/run_guarded.py experiments/unsw_v3_e0b.py --shard i --of 5 --preflight <dir> [--flows ...] [--resume <shard dir>]
    python experiments/run_guarded.py experiments/unsw_v3_e0b.py --merge <preflight dir> <shard dir> ...

The per-variant evaluation is experiments/unsw_v3_e0.run's loop, unchanged in substance (same explainers, cache keys, D8/D14
via unsw_targeted_heldout, D11 via unsw_step6_shap, amendment v3-A1); unsw_v3_e0.py itself is not modified. This module adds
the Budget-B approval (the spec), flow shards, seeding from the pinned E0-A cache restricted to the shard's planned
identities, resource stops and the merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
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
from experiments import unsw_step6_shap as sh  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_v3_e0 as e0  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "e0b_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_e0b"
E0B_VERSION = 1
CHECK_EVERY = 500
MIN_FREE_RAM_GB, MIN_FREE_DISK_GB = 1.0, 10.0


class E0BError(RuntimeError):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def check_pins(spec) -> dict[str, Any]:
    bad = {p: sha(ROOT / p) for p, h in spec["pinned_files_sha256"].items() if sha(ROOT / p) != h}
    if bad:
        raise E0BError(f"pinned files changed: {sorted(bad)}")
    r = spec["budget_a_reuse"]
    src = ROOT / r["source_run"]
    for f, key in (("run_config.json", "run_config_sha256"), ("status.json", "status_sha256")):
        if sha(src / f) != r[key]:
            raise E0BError(f"E0-A {f} changed")
    hdr = json.loads((src / "run_config.json").read_text(encoding="utf-8"))["header"]
    same = {"v3_explain": hdr["v3_explain_sha256"] == spec["pinned_files_sha256"]["src/unsw/v3_explain.py"],
            "physical_repair": hdr["physical_repair_sha256"] == spec["pinned_files_sha256"]["src/unsw/physical_repair.py"],
            "protocol": hdr["protocol_sha256"] == spec["base_protocol"]["sha256"],
            "runner": hdr["code_sha256"] == spec["pinned_files_sha256"]["experiments/unsw_v3_e0.py"],
            "sample": hdr["sample_sha256"] == spec["frozen_identities"]["sample_sha256"],
            "split": hdr["split_digest"] == spec["frozen_identities"]["split_digest"]}
    if not all(same.values()):
        raise E0BError(f"E0-A version identities differ: {same}")
    return {"pinned_files": "all equal", "e0a_header_identity": same, "e0a_header": {k: hdr[k] for k in ("e0_version", "model_sha256", "lime_settings_sha256")}}


def resources() -> dict[str, float]:
    import psutil
    return {"free_ram_gb": psutil.virtual_memory().available / 2**30, "free_disk_gb": shutil.disk_usage(ROOT).free / 2**30}


def build_plan():
    protocol = e0.load_protocol()
    sample = vs.load_frozen_sample(protocol)
    X = vd.load_official_train().set_index("id").loc[sample["id"], vd.feature_order()]
    variants = e0.PRIMARY + e0.SECONDARY
    models = {k: fm.load_final_model(*k) for k in variants}
    latB = e0.enumerate_lattice(sample, X, "B")
    detB = e0.detection(models, X, latB)
    return protocol, sample, X, variants, models, latB, detB


def flow_cost(detB, variants) -> dict[int, float]:
    cost: dict[int, float] = {}
    for key in variants:
        d = detB[key]
        per = 5 * e0.SECONDS["lime"][key[0]] + e0.SECONDS["treeshap"].get(key[0], 0.0)
        counts: dict[int, int] = {}
        for c in d["candidates_evaluated"]:
            counts[c["flow_id"]] = counts.get(c["flow_id"], 0) + 1
        for f in d["detected_flows"]:
            cost[int(f)] = cost.get(int(f), 0.0) + (counts.get(int(f), 0) + 1) * per
    return cost


def partition(cost: dict[int, float], n: int, all_flows) -> list[list[int]]:
    shards, load = [[] for _ in range(n)], [0.0] * n
    for f in sorted((int(x) for x in all_flows), key=lambda x: (-cost.get(x, 0.0), x)):
        i = min(range(n), key=lambda j: (load[j], j))
        shards[i].append(f)
        load[i] += cost.get(f, 0.0)
    return [sorted(s) for s in shards]


def planned_identities(models, det, X, variants, flows=None) -> set[str]:
    seeds = sorted(set(e0.PART_B) | set(e0.HELDOUT) | {e0.SEARCH_SEED})
    plan = set()
    for key in variants:
        m, d = models[key], det[key]
        st = vx.settings_hash(vx.lime_settings(len(m.features)))
        cs = [c for c in d["candidates_evaluated"] if flows is None or c["flow_id"] in flows]
        rows = {vx.vector_key(X.loc[c["flow_id"]], m.features) for c in cs} | {vx.vector_key(c["candidate_row"], m.features) for c in cs}
        plan |= {vx.ExplanationCache.key("lime", m.sha256, m.feature_set, st, s, v) for v in rows for s in seeds}
        if key[0] in e0.TREES:
            kind = "probability" if key[0] == "random_forest" else "log_odds"
            plan |= {vx.ExplanationCache.key("treeshap", m.sha256, m.feature_set, kind, None, v) for v in rows}
    return plan


def read_cache_index(path: Path, source_v3_explain: str):
    """key -> (keep decision, flow, explainer, variant); streaming, the file is only read."""
    idx = {}
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            rec = json.loads(ln)
            idx[rec["key"]] = (e0.seed_decision(rec, source_v3_explain), int(rec.get("flow", -1)), rec.get("explainer"), rec.get("variant"))
    return idx


# ---------------------------------------------------------------------------------------------------------------------
def preflight_check() -> Path:
    spec = load_spec()
    if not spec["status"].startswith("APPROVED"):
        raise E0BError("E0-B spec not approved")
    t0 = time.perf_counter()
    rep: dict[str, Any] = {"spec_sha256": sha(SPEC_PATH), "pins": check_pins(spec), "resources_start": resources()}
    a = spec["budget_a_reuse"]
    if sha(ROOT / a["cache"]) != a["cache_sha256"]:
        raise E0BError("E0-A cache SHA-256 differs from the pin")
    protocol, sample, X, variants, models, latB, detB = build_plan()
    plan = e0.plan_counts(detB, variants)
    plan["candidates_total_unique"] = sum(len(v) for v in latB.values())
    exp = spec["expected_plan"]
    rep["plan"] = {"unique_candidates": plan["candidates_total_unique"], "lime_calls_total": plan["lime_calls_total"],
                   "treeshap_total": plan["treeshap_total"], "per_variant": plan["per_variant"],
                   "matches_expected": plan["candidates_total_unique"] == exp["unique_candidates"] and plan["lime_calls_total"] == exp["lime_calls_total"]
                   and plan["treeshap_total"] == exp["treeshap_total"]}
    # A subset of B
    latA = e0.enumerate_lattice(sample, X, "A")
    detA = e0.detection(models, X, latA)
    uidsA = {c["candidate_uid"] for v in latA.values() for c in v}
    uidsB = {c["candidate_uid"] for v in latB.values() for c in v}
    rowsA = {c["candidate_uid"]: vx.vector_key(c["candidate_row"], vd.feature_order()) for v in latA.values() for c in v}
    rowsB = {c["candidate_uid"]: vx.vector_key(c["candidate_row"], vd.feature_order()) for v in latB.values() for c in v}
    det_sub = {f"{k[0]}_{k[1]}": {c["candidate_uid"] for c in detA[k]["candidates_evaluated"]} <= {c["candidate_uid"] for c in detB[k]["candidates_evaluated"]}
               for k in variants}
    rep["a_subset_of_b"] = {"lattice_A": len(uidsA), "lattice_B": len(uidsB), "A_uids_in_B": len(uidsA & uidsB),
                            "same_vectors_for_A_uids": all(rowsA[u] == rowsB[u] for u in uidsA & uidsB),
                            "detected_A_subset_of_detected_B": det_sub,
                            "rule_d_flows_identical": all(detA[k]["flows_not_detected"] == detB[k]["flows_not_detected"] for k in variants)}
    # identities and reuse
    planB = planned_identities(models, detB, X, variants)
    planA = planned_identities(models, detA, X, variants)
    hdrA = json.loads((ROOT / a["source_run"] / "run_config.json").read_text(encoding="utf-8"))["header"]
    idx = read_cache_index(ROOT / a["cache"], hdrA["v3_explain_sha256"])
    keep = {k for k, v in idx.items() if v[0] == "keep"}
    reused = planB & keep
    rep["identities"] = {"planned_B_part_b_and_treeshap": len(planB), "planned_A": len(planA), "planA_subset_planB": planA <= planB,
                         "e0a_cache_entries": len(idx), "e0a_entries_kept_by_seed_decision": len(keep),
                         "e0a_entries_in_planB": len(set(idx) & planB), "reused": len(reused), "new_to_compute": len(planB - reused),
                         "e0a_entries_not_in_planB": len(set(idx) - planB),
                         "e0a_entries_dropped_by_seed_decision": {d: sum(1 for v in idx.values() if v[0] == d) for d in sorted({v[0] for v in idx.values()})},
                         "note": "confirmation (401-404) identities are created only for D8 candidates and are not in the advance plan; E0-A had none"}
    # bit-identical re-explanation of reused entries with the current code
    rng = random.Random(20261124)
    train = ncv.load_v3_train(ncv.load_protocol())
    lime_keys = sorted(k for k in reused if idx[k][2] == "lime")
    rf_keys = sorted(k for k in reused if idx[k][2] == "treeshap" and str(idx[k][3]).startswith("random_forest"))
    xgb_keys = sorted(k for k in reused if idx[k][2] == "treeshap" and str(idx[k][3]).startswith("xgboost"))
    pick = set(rng.sample(lime_keys, 40) + rng.sample(rf_keys, 10) + rng.sample(xgb_keys, 10))
    rep["reexplain"] = reexplain_check(pick, ROOT / a["cache"], models, X, detB, variants, train["X"])
    # shards
    cost = flow_cost(detB, variants)
    shards = partition(cost, spec["execution"]["shards"], sample["id"])
    rep["shards"] = {"n": len(shards), "flows_per_shard": [len(s) for s in shards],
                     "planned_cost_hours_single_process": [round(sum(cost.get(f, 0.0) for f in s) / 3600, 2) for s in shards],
                     "disjoint_and_complete": sorted(f for s in shards for f in s) == sorted(int(x) for x in sample["id"])}
    rep["resources_end"] = resources()
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    checks = [rep["plan"]["matches_expected"], rep["a_subset_of_b"]["A_uids_in_B"] == len(uidsA), rep["a_subset_of_b"]["same_vectors_for_A_uids"],
              all(det_sub.values()), rep["a_subset_of_b"]["rule_d_flows_identical"], rep["identities"]["planA_subset_planB"],
              rep["reexplain"]["all_identical"], rep["shards"]["disjoint_and_complete"],
              rep["resources_end"]["free_disk_gb"] >= MIN_FREE_DISK_GB]
    rep["passed"] = bool(all(checks))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_ROOT / f"preflight_{stamp}"
    out.mkdir(parents=True)
    e0._write(out / "shards.json", {"spec_sha256": sha(SPEC_PATH), "shards": shards})
    rep["shards_json_sha256"] = sha(out / "shards.json")
    e0._write(out / "preflight.json", rep)
    print(json.dumps({k: rep[k] for k in ("passed", "plan", "a_subset_of_b", "identities", "reexplain", "shards", "seconds")}, indent=1, default=str)[:6000])
    return out


def reexplain_check(keys: set, cache_path: Path, models, X, detB, variants, train_X) -> dict[str, Any]:
    """Find the vectors behind the sampled keys (via the B plan) and recompute them with the current code."""
    stored = {}
    with open(cache_path, "r", encoding="utf-8") as f:
        for ln in f:
            rec = json.loads(ln)
            if rec["key"] in keys:
                stored[rec["key"]] = rec["weights"]
    found, same, detail = 0, 0, []
    for key in variants:
        m = models[key]
        st = vx.settings_hash(vx.lime_settings(len(m.features)))
        codec = lex = tex = None
        rows = {}
        for c in detB[key]["candidates_evaluated"]:
            rows[vx.vector_key(X.loc[c["flow_id"]], m.features)] = X.loc[c["flow_id"]]
            rows[vx.vector_key(c["candidate_row"], m.features)] = c["candidate_row"]
        for vkey, row in rows.items():
            for s in sorted(set(e0.PART_B)):
                k = vx.ExplanationCache.key("lime", m.sha256, m.feature_set, st, s, vkey)
                if k in keys:
                    if codec is None:
                        codec = vx.Codec(train_X, m.features)
                        lex = vx.build_lime_explainer(train_X, codec)
                    w = vx.lime_weights(lex, codec, m.pipeline, row, s)
                    found += 1
                    same += int(w == stored[k])
                    detail.append({"variant": f"{key[0]}_{key[1]}", "explainer": "lime", "identical": w == stored[k]})
            if key[0] in e0.TREES:
                kind = "probability" if key[0] == "random_forest" else "log_odds"
                k = vx.ExplanationCache.key("treeshap", m.sha256, m.feature_set, kind, None, vkey)
                if k in keys:
                    if tex is None:
                        tex, kd = vx.build_tree_explainer(key[0], m.pipeline, vx.shap_background(train_X, m.pipeline))
                    ws, _ = vx.shap_weights(key[0], m.pipeline, tex, kind, row.to_frame().T.infer_objects(), m.features, return_gaps=True, on_excess="flag")
                    found += 1
                    same += int(ws[0] == stored[k])
                    detail.append({"variant": f"{key[0]}_{key[1]}", "explainer": "treeshap", "identical": ws[0] == stored[k]})
    return {"sampled": len(keys), "found": found, "identical": same, "all_identical": found == len(keys) and same == found, "detail": detail}


# ---------------------------------------------------------------------------------------------------------------------
class Interrupted(RuntimeError):
    pass


def run_shard(shard: int, of: int, preflight_dir: str, resume: str | None = None, flows_override=None, max_new: int | None = None,
              tag: str = "", log=print) -> dict[str, Any]:
    spec = load_spec()
    if not spec["status"].startswith("APPROVED"):
        raise E0BError("E0-B spec not approved")
    pins = check_pins(spec)
    pf = (ROOT / preflight_dir).resolve()
    pre = json.loads((pf / "preflight.json").read_text(encoding="utf-8"))
    if not pre.get("passed") or pre["spec_sha256"] != sha(SPEC_PATH) or pre["shards_json_sha256"] != sha(pf / "shards.json"):
        raise E0BError("preflight not passed, or spec / shard file changed since the preflight")
    shards = json.loads((pf / "shards.json").read_text(encoding="utf-8"))["shards"]
    if len(shards) != of and flows_override is None:
        raise E0BError(f"preflight has {len(shards)} shards, not {of}")
    flows = sorted(int(f) for f in (flows_override if flows_override is not None else shards[shard]))
    protocol, sample, X, variants, models, latB_all, detB_all = build_plan()
    lattice = {f: latB_all[f] for f in flows}
    # detection from the full-batch computation over all 263 flows (identical for every shard partition; recomputing it on
    # a shard's subset changed LR probabilities in the last digit - batch-size effect found in the 2-shard preflight run)
    det = subset_detection(detB_all, lattice, flows)
    del latB_all, detB_all
    train = ncv.load_v3_train(ncv.load_protocol())
    if train["split_digest"] != protocol["data"]["split_digest"]:
        raise E0BError("v3 split digest differs from the protocol")
    pinsbg = protocol["explanations"]["treeshap_background"]
    pos = vx.background_positions(len(train["X"]))
    bg = {"official_ids_sha256": hashlib.sha256(",".join(map(str, train["ids"][pos])).encode()).hexdigest()}
    if bg["official_ids_sha256"] != pinsbg["official_ids_sha256"]:
        raise E0BError("TreeSHAP background rows differ from the protocol pin")
    for key in variants:
        if key[0] in e0.TREES:
            h = vx.array_sha256(vx.shap_background(train["X"], models[key].pipeline))
            if h != pinsbg["matrix_sha256"][f"{key[0]}_{key[1]}"]:
                raise E0BError(f"TreeSHAP background matrix of {key} differs from the protocol pin")
            bg[f"{key[0]}_{key[1]}"] = h
    header = e0.header_for(protocol, sample, models, "B", flows, variants, train["split_digest"], bg)
    header.update({"e0b_version": E0B_VERSION, "e0b_spec_sha256": sha(SPEC_PATH), "e0b_code_sha256": sha(Path(__file__)),
                   "preflight": str(pf.relative_to(ROOT)).replace("\\", "/"), "shard": shard, "of": of, "tag": tag})
    plan = e0.plan_counts(det, variants)
    plan["candidates_total_unique"] = sum(len(v) for v in lattice.values())
    plan["flows"] = len(flows)
    if resume:
        run_dir = (ROOT / resume).resolve()
        stored = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["header"]
        diff = sorted(k for k in header if json.dumps(stored.get(k), sort_keys=True, default=str) != json.dumps(header[k], sort_keys=True, default=str))
        if diff:
            raise E0BError(f"cannot resume {run_dir}: header differs on {diff}")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = OUTPUT_ROOT / f"e0_budgetB{('_' + tag) if tag else ''}_s{shard}of{of}_{stamp}"
        run_dir.mkdir(parents=True)
        seeded = seed_from_a(run_dir / e0.CACHE, spec, planned_identities(models, det, X, variants))
        e0._write(run_dir / "run_config.json", {"header": header, "plan": plan, "official_test_used": False, "pins": pins,
                                                 "rule_d": protocol["experiments"]["E0_exhaustive_physical_v1"]["rule_d"],
                                                 "success_rule": protocol["success_criteria"], "seeded_from": seeded})
    cache = vx.ExplanationCache(run_dir / e0.CACHE)
    for k in list(cache.entries):                       # memory only: share feature-name strings; values unchanged
        cache.entries[k] = {sys.intern(f): v for f, v in cache.entries[k].items()}
    counters = {"computed": 0, "pruned": 0}
    model_sha = {k: m.sha256 for k, m in models.items()}
    del models                                          # memory only: each variant's model is reloaded (hash-checked) when it runs

    def guard():
        if counters["computed"] % CHECK_EVERY == 0:
            r = resources()
            if r["free_ram_gb"] < MIN_FREE_RAM_GB or r["free_disk_gb"] < MIN_FREE_DISK_GB:
                raise Interrupted(f"resource stop: {r}")
        if max_new is not None and counters["computed"] >= max_new:
            raise Interrupted(f"stopped after {counters['computed']} new explanations (test limit)")

    e0._write(run_dir / "status.json", {"state": "running", "plan": plan, "cached": len(cache.entries), "dropped_lines": cache.dropped_lines,
                                        "updated_at_utc": datetime.now(timezone.utc).isoformat()})
    t0 = time.perf_counter()
    train_X = train["X"]
    results = {}
    try:
        for key in variants:
            m, d = fm.load_final_model(*key), det[key]
            if m.sha256 != model_sha[key]:
                raise E0BError(f"{key} changed during the run")
            name = f"{key[0]}_{key[1]}"
            codec = vx.Codec(train_X, m.features)
            lime_ex = vx.build_lime_explainer(train_X, codec)
            st = vx.settings_hash(vx.lime_settings(len(m.features)))

            def explain_fn(model_key, flow, row, seed, m=m, codec=codec, lime_ex=lime_ex, st=st):
                k = cache.key("lime", m.sha256, m.feature_set, st, int(seed), vx.vector_key(row, m.features))
                if k not in cache.entries:
                    guard()
                    counters["computed"] += 1
                return cache.get_or_compute(k, lambda: vx.lime_weights(lime_ex, codec, m.pipeline, row, int(seed)),
                                            {"explainer": "lime", "variant": name, "flow": int(flow), "seed": int(seed)})

            cands = [{"candidate_uid": c["candidate_uid"], "model_key": name, "sample_position": c["flow_id"],
                      "original_row": X.loc[c["flow_id"]], "candidate_row": c["candidate_row"],
                      **{k2: c[k2] for k2 in ("assignment", "n_edited_features", "physical_status", "physical_unverified", "primary_changes", "derived_changes")},
                      "p_attack_original": float(d["p_orig"][c["flow_id"]]), "p_attack_candidate": float(d["p_cand"][c["candidate_uid"]]),
                      "physically_valid_claimed": False} for c in d["candidates_evaluated"]]
            ev = ho.evaluate_candidates(cands, explain_fn, heldout_seeds=e0.HELDOUT, part_b_seeds=e0.PART_B, search_seed=e0.SEARCH_SEED, key_fn=e0.candidate_key)
            summ = pd.DataFrame(ev["summary"])
            if len(summ):
                summ["lime_success"] = summ["exceeds_heldout_both"].astype(bool) & (summ["physical_status"] == "consistent_with_checked_rules")
                flagged = [c for c in cands if c["candidate_uid"] in set(summ.loc[summ["exceeds_heldout_both"].astype(bool), "candidate_uid"])]
                conf = pd.DataFrame(ho.evaluate_candidates(flagged, explain_fn, heldout_seeds=e0.CONFIRM, part_b_seeds=e0.CONFIRM,
                                                           search_seed=e0.SEARCH_SEED, key_fn=e0.candidate_key)["summary"])
                summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
                passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
                summ["confirmation_passed"] = summ["candidate_uid"].isin(passed)
                summ["confirmed_lime_success"] = summ["lime_success"] & summ["confirmation_passed"]
            if key[0] in e0.TREES and len(summ):
                tex, kind = vx.build_tree_explainer(key[0], m.pipeline, vx.shap_background(train_X, m.pipeline))

                def shap_w(row, flow, m=m, tex=tex, kind=kind, key=key, name=name):
                    k = cache.key("treeshap", m.sha256, m.feature_set, kind, None, vx.vector_key(row, m.features))
                    if k not in cache.entries:
                        guard()
                        counters["computed"] += 1

                    def compute(row=row):
                        ws, gaps = vx.shap_weights(key[0], m.pipeline, tex, kind, row.to_frame().T.infer_objects(), m.features,
                                                   return_gaps=True, on_excess="flag")
                        return ws[0], {"additivity_gap": gaps[0], "numerically_reliable": bool(gaps[0] <= vx.ADDITIVITY_TOL)}
                    w = cache.get_or_compute(k, compute, {"explainer": "treeshap", "variant": name, "flow": int(flow)})
                    return w, float(cache.meta[k].get("additivity_gap", float("nan")))

                extra = []
                for c in cands:
                    f = c["sample_position"]
                    (so, gap_o), (sc, gap_c) = shap_w(c["original_row"], f), shap_w(c["candidate_row"], f)
                    lo = {s: explain_fn(name, f, c["original_row"], s) for s in e0.HELDOUT}
                    lc = {s: explain_fn(name, f, c["candidate_row"], s) for s in e0.HELDOUT}
                    met = sh.shap_pair(so, sc)
                    ref = sh.d11_reference(so, lo, e0.HELDOUT)
                    flags = sh.d11_flags(met, ref, True, c["physical_status"])
                    rq5 = vx.rq5_matched(lo, lc, so, sc)
                    extra.append({"candidate_uid": c["candidate_uid"], "shap_additivity_gap_orig": gap_o, "shap_additivity_gap_cand": gap_c,
                                  **{f"shap_{k2}": v for k2, v in met.items()},
                                  "d11_j_ref": ref["j_ref"], "d11_rho_ref": ref["rho_ref"], **flags,
                                  **{f"rq5_{k2}": v for k2, v in rq5.items() if k2 != "lime_seeds"}})
                summ = e0.apply_d11_reliability(summ.merge(pd.DataFrame(extra), on="candidate_uid", how="left"))
            meta = sample.set_index("id")[["attack_cat", "is_tcp", "short_flow", "tier"]]
            if len(summ):
                summ = summ.join(meta, on="sample_position")
            e0._write(run_dir / f"summary_{name}.csv", summ)
            e0._write(run_dir / f"noise_bands_{name}.csv", pd.DataFrame(ev["bands"]))
            e0._write(run_dir / f"per_seed_{name}.csv", pd.DataFrame(ev["per_seed"]))
            results[name] = {"flows_detected": len(d["detected_flows"]), "flows_not_detected_rule_d": d["flows_not_detected"],
                             "candidates_evaluated": int(len(summ)), "candidates_not_detected": d["candidates_not_detected"]}
            # memory only: this variant's entries are never looked up again (keys contain the model SHA-256); the file keeps them
            done_keys = [k for k, mt in cache.meta.items() if mt.get("variant") == name]
            for k in done_keys:
                cache.entries.pop(k, None)
                cache.meta.pop(k, None)
            counters["pruned"] += len(done_keys)
            del m, codec, lime_ex
            e0._write(run_dir / "status.json", {"state": "running", "variants_done": list(results), "computed_now": counters["computed"],
                                                "cached": len(cache.entries), "resources": resources(), "updated_at_utc": datetime.now(timezone.utc).isoformat()})
            log(f"[shard {shard}] {name}: {results[name]} computed_now={counters['computed']} {time.perf_counter() - t0:.0f}s")
    except Exception as exc:
        e0._write(run_dir / "status.json", {"state": "interrupted" if isinstance(exc, Interrupted) else "failed",
                                            "reason": f"{type(exc).__name__}: {exc}", "variants_done": list(results),
                                            "computed_now": counters["computed"], "cached": len(cache.entries),
                                            "updated_at_utc": datetime.now(timezone.utc).isoformat()})
        raise
    after = {f"{k[0]}_{k[1]}": fm.file_sha256(fm.model_path(*k)) for k in variants}
    if after != header["model_sha256"]:
        raise E0BError("a model file changed during the run")
    status = {"state": "complete", "results": results, "computed_now": counters["computed"], "cached_in_memory_at_end": len(cache.entries),
              "pruned_from_memory": counters["pruned"],
              "dropped_lines": cache.dropped_lines, "elapsed_seconds": round(time.perf_counter() - t0, 1), "model_sha256_after_run": after,
              "official_test_used": False, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    e0._write(run_dir / "status.json", status)
    return {"run_dir": str(run_dir), "status": status}


def subset_detection(detB_all, lattice, flows) -> dict:
    fs = set(int(f) for f in flows)
    out = {}
    for k, d in detB_all.items():
        det_flows = [f for f in d["detected_flows"] if f in fs]
        out[k] = {"p_orig": d["p_orig"], "p_cand": d["p_cand"],
                  "flows_not_detected": [f for f in d["flows_not_detected"] if f in fs],
                  "detected_flows": det_flows,
                  "candidates_evaluated": [c for c in d["candidates_evaluated"] if c["flow_id"] in fs],
                  "candidates_not_detected": sum(1 for f in det_flows for c in lattice[f] if d["p_cand"][c["candidate_uid"]] < fm.DECISION_THRESHOLD),
                  "candidates_of_undetected_flows": sum(len(lattice[f]) for f in lattice if d["p_orig"][f] < fm.DECISION_THRESHOLD)}
    return out


def seed_from_a(dest: Path, spec, plan: set[str]) -> dict[str, Any]:
    """Copy E0-A entries that are planned identities of THIS shard and kept by e0.seed_decision; the source is only read."""
    a = spec["budget_a_reuse"]
    src = ROOT / a["cache"]
    if sha(src) != a["cache_sha256"]:
        raise E0BError("E0-A cache SHA-256 differs from the pin")
    hdr = json.loads((ROOT / a["source_run"] / "run_config.json").read_text(encoding="utf-8"))["header"]
    kept, counts = 0, {}
    with open(src, "r", encoding="utf-8") as fi, open(dest, "w", encoding="utf-8", newline="\n") as fo:
        for ln in fi:
            rec = json.loads(ln)
            if rec["key"] not in plan:
                continue
            dec = e0.seed_decision(rec, hdr["v3_explain_sha256"])
            counts[dec] = counts.get(dec, 0) + 1
            if dec == "keep":
                fo.write(ln if ln.endswith("\n") else ln + "\n")
                kept += 1
    return {"source": a["cache"], "source_sha256": a["cache_sha256"], "lines_copied": kept, "decisions_for_planned_keys": counts,
            "copied_sha256": sha(dest)}


# ---------------------------------------------------------------------------------------------------------------------
def merge(preflight_dir: str, shard_dirs: list[str], name: str = "") -> Path:
    spec = load_spec()
    check_pins(spec)
    pf = (ROOT / preflight_dir).resolve()
    shards_def = json.loads((pf / "shards.json").read_text(encoding="utf-8"))["shards"]
    dirs = [(ROOT / d).resolve() for d in shard_dirs]
    cfgs = [json.loads((d / "run_config.json").read_text(encoding="utf-8")) for d in dirs]
    stats = [json.loads((d / "status.json").read_text(encoding="utf-8")) for d in dirs]
    if any(s["state"] != "complete" for s in stats):
        raise E0BError("not every shard is complete")
    ignore = {"flows", "shard", "of", "tag", "e0b_code_sha256"}
    h0 = {k: v for k, v in cfgs[0]["header"].items() if k not in ignore}
    for c in cfgs[1:]:
        if {k: v for k, v in c["header"].items() if k not in ignore} != h0:
            raise E0BError("shard headers differ beyond the shard fields")
    flows = [f for c in cfgs for f in c["header"]["flows"]]
    full = len(dirs) == len(shards_def)
    if len(flows) != len(set(flows)):
        raise E0BError("shards overlap")
    protocol, sample, X, variants, models, latB, detB = build_plan()
    if full and sorted(flows) != sorted(int(x) for x in sample["id"]):
        raise E0BError("union of shard flows is not the 263 frozen flows")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_ROOT / f"e0_budgetB_merged{('_' + name) if name else ''}_{stamp}"
    out.mkdir(parents=True)
    keys, dups, lines = {}, 0, 0
    for d in dirs:
        with open(d / e0.CACHE, "r", encoding="utf-8") as f:
            for ln in f:
                rec = json.loads(ln)
                lines += 1
                wh = hashlib.sha256(json.dumps(rec["weights"], sort_keys=True).encode()).hexdigest()[:20]
                if rec["key"] in keys:
                    dups += 1
                    if keys[rec["key"]] != wh:
                        raise E0BError(f"conflicting duplicate cache entry {rec['key']}")
                keys[rec["key"]] = wh
    det_sub = {k: {**detB[k], "candidates_evaluated": [c for c in detB[k]["candidates_evaluated"] if c["flow_id"] in set(flows)],
                   "detected_flows": [f for f in detB[k]["detected_flows"] if f in set(flows)]} for k in variants}
    plan = planned_identities(models, det_sub, X, variants)
    res = {"shards": [str(d.relative_to(ROOT)).replace("\\", "/") for d in dirs], "flows": len(flows), "full": full,
           "cache": {"lines": lines, "unique_keys": len(keys), "duplicate_identical": dups, "planned_identities": len(plan),
                     "planned_missing": len(plan - set(keys)), "outside_plan_confirmation_or_other": len(set(keys) - plan)},
           "variants": {}}
    manifest = {}
    for (mk, fs) in variants:
        nm = f"{mk}_{fs}"
        for kind in ("summary", "noise_bands", "per_seed"):
            parts = [pd.read_csv(d / f"{kind}_{nm}.csv", float_precision="round_trip") for d in dirs]
            dfm = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]
            e0._write(out / f"{kind}_{nm}.csv", dfm)
        s = pd.read_csv(out / f"summary_{nm}.csv", float_precision="round_trip")
        for c in ("exceeds_heldout_both", "lime_success", "confirmation_evaluated", "confirmation_passed", "confirmed_lime_success"):
            if c in s:
                s[c] = s[c].astype(bool)
        flows_det = len(set(detB[(mk, fs)]["detected_flows"]) & set(flows))
        v = {"flows_detected": flows_det, "candidates_evaluated": int(len(s)),
             "candidates_not_detected": sum(1 for c in latB_cands(latB, flows) if c["flow_id"] in detB[(mk, fs)]["detected_flows"]
                                            and detB[(mk, fs)]["p_cand"][c["candidate_uid"]] < fm.DECISION_THRESHOLD),
             "by_status": {k: int(x) for k, x in s["physical_status"].value_counts().items()},
             "d8_exceeds_heldout_both": int(s["exceeds_heldout_both"].sum()), "lime_success": int(s["lime_success"].sum()),
             "confirmed_lime_success": int(s["confirmed_lime_success"].sum()),
             "flows_with_confirmed_success": int(s.loc[s["confirmed_lime_success"], "sample_position"].nunique()),
             "flows_with_any_d8": int(s.loc[s["exceeds_heldout_both"], "sample_position"].nunique())}
        if mk in e0.TREES:
            s["shap_success"] = s["shap_success"].astype(bool)
            s["shap_pair_reliable"] = s["shap_pair_reliable"].astype(bool)
            v["d11_successes"] = int(s["shap_success"].sum())
            v["d11_flows_with_success"] = int(s.loc[s["shap_success"], "sample_position"].nunique())
            v["d11_indeterminate_pairs"] = int((~s["shap_pair_reliable"]).sum())
            v["d11_successes_unamended"] = int(s["shap_success_unamended"].astype(bool).sum())
        res["variants"][nm] = v
    for p in sorted(out.glob("*.csv")):
        manifest[p.name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    for d in dirs:
        for p in sorted(d.iterdir()):
            manifest[f"{d.name}/{p.name}"] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    e0._write(out / "file_manifest.json", manifest)
    e0._write(out / "merge.json", res)
    print(json.dumps(res, indent=1, default=str)[:6000])
    return out


def latB_cands(latB, flows):
    fs = set(flows)
    return [c for f, cs in latB.items() if f in fs for c in cs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preflight-check", action="store_true")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--of", type=int, default=5)
    ap.add_argument("--preflight", default=None)
    ap.add_argument("--flows", nargs="+", type=int, default=None, help="smoke only: explicit flows (tagged run)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-new-explanations", type=int, default=None)
    ap.add_argument("--merge", nargs="+", default=None, metavar="DIR", help="<preflight dir> <shard dir> ...")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    if a.preflight_check:
        print(preflight_check())
    elif a.merge:
        print(merge(a.merge[0], a.merge[1:], a.name))
    elif a.shard is not None:
        if a.flows is not None and not a.tag:
            raise SystemExit("--flows needs --tag (smoke runs are labelled)")
        out = run_shard(a.shard, a.of, a.preflight, a.resume, a.flows, a.max_new_explanations, a.tag)
        print(json.dumps(out, indent=1, default=str)[:3000])
    else:
        ap.error("choose --preflight-check, --shard or --merge")


if __name__ == "__main__":
    main()
