"""Independent audit of E0 Budget B (spec experiments/e0b_spec_v3.json).

    python experiments/run_guarded.py experiments/unsw_v3_e0b_audit.py <merged dir>

Separate code from experiments/unsw_v3_e0b.py for every counted result. Shared, frozen pieces only: the physical_v1 lattice
(src/unsw/physical_repair.valid_lattice_candidates), the pinned models' predict_attack_proba, the cache key format
(v3_explain.ExplanationCache.key / vector_key) and, for the re-explanation sample, vx.lime_weights / vx.shap_weights.
Checks:
  1. re-enumerates the Budget-B lattice (26,597 unique candidates) and recomputes detection per variant (Rule D)
  2. every planned explanation identity is present in the shard caches; the reused (E0-A) / new split
  3. D8, D14, lime_success, D11 (amendment v3-A1) and per-flow success recomputed from cached weights with its own metrics,
     compared with the merged summaries for every candidate and variant
  4. every Budget-A candidate's results equal the frozen E0-A summaries
  5. 300 random NEW entries re-explained bit-identically; model and pinned-file hashes re-checked
Memory: caches are streamed one variant at a time.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

HO, PB, CF = (22, 33, 44, 55), (11, 22, 33, 44, 55), (401, 402, 403, 404)
VARIANTS = [(m, fs) for fs in ("full42", "no_ttl39") for m in ("random_forest", "xgboost", "mlp")] + \
           [("logistic_regression", "full42"), ("logistic_regression", "no_ttl39")]
TREES = {"random_forest", "xgboost"}
TOL = 1e-12


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def order(w):
    return sorted(w, key=lambda f: (-abs(w[f]), f))


def j10(a, b):
    A, B = set(order(a)[:10]), set(order(b)[:10])
    return len(A & B) / len(A | B)


def rho(a, b):
    oa, ob = order(a), order(b)
    pos = {f: i for i, f in enumerate(ob)}
    r = np.corrcoef(np.arange(len(oa), dtype=float), np.array([pos[f] for f in oa], dtype=float))[0, 1]
    return 0.0 if np.isnan(r) else float(r)


def rho_abs(a, b):
    fs = list(a)
    r = spearmanr([abs(a[f]) for f in fs], [abs(b[f]) for f in fs]).statistic
    return float(r) if np.isfinite(r) else float("nan")


def band(ws, seeds):
    ps = list(itertools.combinations(sorted(seeds), 2))
    return min(j10(ws[x], ws[y]) for x, y in ps), min(rho(ws[x], ws[y]) for x, y in ps)


def main(merged: Path):
    spec = json.loads((ROOT / "experiments/e0b_spec_v3.json").read_text(encoding="utf-8"))
    mj = json.loads((merged / "merge.json").read_text(encoding="utf-8"))
    shards = [ROOT / s for s in mj["shards"]]
    rep = {"merged": str(merged), "checks": {}}
    ck = rep["checks"]
    ck["pinned_files"] = {p: sha(ROOT / p) == h for p, h in spec["pinned_files_sha256"].items()}
    protocol = json.loads((ROOT / "experiments/step6_protocol_v3.json").read_text(encoding="utf-8"))
    sample = vs.load_frozen_sample(protocol)
    ck["sample_digest"] = vs.sample_digest(sample) == spec["frozen_identities"]["sample_sha256"]
    X = vd.load_official_train().set_index("id").loc[sample["id"], vd.feature_order()]
    flows = sorted(int(f) for s in shards for f in json.loads((s / "run_config.json").read_text(encoding="utf-8"))["header"]["flows"])
    full = mj["full"]
    # 1. lattice and detection
    lat = {}
    for f in flows:
        lat[f] = [(f"{f}:{vx.vector_key(c, vd.feature_order())[:16]}", c, v) for _, c, v in pr.valid_lattice_candidates(X.loc[f], "B")]
    n_unique = sum(len(v) for v in lat.values())
    ck["lattice_unique_candidates"] = n_unique
    if full:
        ck["lattice_matches_spec"] = n_unique == spec["expected_plan"]["unique_candidates"]
    rows = pd.DataFrame([c for v in lat.values() for _, c, _ in v])[vd.feature_order()].infer_objects()
    uids = [u for v in lat.values() for u, _, _ in v]
    cflow = {u: f for f, v in lat.items() for u, _, _ in v}
    crow = {u: c for v in lat.values() for u, c, _ in v}
    cstatus = {u: vv["status"] for v in lat.values() for u, _, vv in v}
    detected, models_sha = {}, {}
    for k in VARIANTS:
        m = fm.load_final_model(*k)
        models_sha[k] = m.sha256
        po = dict(zip(X.loc[flows].index.astype(int), m.predict_attack_proba(X.loc[flows])))
        pc = dict(zip(uids, m.predict_attack_proba(rows)))
        df_ = [f for f in flows if po[f] >= 0.5]
        detected[k] = {"flows": df_, "cands": [u for u in uids if cflow[u] in df_ and pc[u] >= 0.5],
                       "not_detected": sum(1 for u in uids if cflow[u] in df_ and pc[u] < 0.5)}
        ck.setdefault("model_hash_ok", True)
        ck["model_hash_ok"] &= fm.file_sha256(fm.model_path(*k)) == m.sha256 == fm.PINNED_SHA256[k]
        del m
    train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
    # A frozen summaries
    arun = ROOT / spec["budget_a_reuse"]["source_run"]
    a_keys = set()
    with open(ROOT / spec["budget_a_reuse"]["cache"], "r", encoding="utf-8") as f:
        for ln in f:
            a_keys.add(ln[9:73] if ln.startswith('{"key": "') else json.loads(ln)["key"])
    per_variant, all_new = {}, []
    for k in VARIANTS:
        name = f"{k[0]}_{k[1]}"
        m = fm.load_final_model(*k)
        feats = m.features
        st = vx.settings_hash(vx.lime_settings(len(feats)))
        kind = {"random_forest": "probability", "xgboost": "log_odds"}.get(k[0])
        # stream this variant's entries
        W, G = {}, {}
        tag = f'"variant": "{name}"'
        for s in shards:
            with open(s / "explanations_cache.jsonl", "r", encoding="utf-8") as f:
                for ln in f:
                    if tag in ln:
                        rec = json.loads(ln)
                        W[rec["key"]] = rec["weights"]
                        if rec.get("explainer") == "treeshap":
                            G[rec["key"]] = rec.get("additivity_gap")
        lk = lambda row, s: vx.ExplanationCache.key("lime", m.sha256, m.feature_set, st, s, vx.vector_key(row, feats))  # noqa: E731
        tk = lambda row: vx.ExplanationCache.key("treeshap", m.sha256, m.feature_set, kind, None, vx.vector_key(row, feats))  # noqa: E731
        summ = pd.read_csv(merged / f"summary_{name}.csv", float_precision="round_trip").set_index("candidate_uid")
        res = {"candidates_detected_audit": len(detected[k]["cands"]), "candidates_in_summary": int(len(summ)),
               "same_candidate_set": set(summ.index) == set(detected[k]["cands"]), "not_detected_audit": detected[k]["not_detected"],
               "flows_detected_audit": len(detected[k]["flows"])}
        planned, missing = set(), 0
        mism = {"d8": 0, "conf": 0, "lime_success": 0, "j": 0, "r": 0, "d11": 0}
        d8n = confn = lsn = d11n = 0
        flows_conf, flows_d11 = set(), set()
        bands = {}
        for u in detected[k]["cands"]:
            f = cflow[u]
            orow, cr = X.loc[f], crow[u]
            for s in PB:
                planned |= {lk(orow, s), lk(cr, s)}
            if kind:
                planned |= {tk(orow), tk(cr)}
            if f not in bands:
                wo = {s: W.get(lk(orow, s)) for s in HO}
                if any(v is None for v in wo.values()):
                    missing += 1
                    continue
                bands[f] = [wo, band(wo, HO), None]
            wo, bh, bc = bands[f]
            wc = {s: W.get(lk(cr, s)) for s in HO}
            if any(v is None for v in wc.values()):
                missing += 1
                continue
            jm = float(np.mean([j10(wo[s], wc[s]) for s in HO]))
            rm = float(np.mean([rho(wo[s], wc[s]) for s in HO]))
            d8 = jm < bh[0] and rm < bh[1]
            conf = False
            if d8:
                if bc is None:
                    for s in CF:
                        wo[s] = W[lk(orow, s)]
                    bands[f][2] = bc = band(wo, CF)
                wc2 = {s: W[lk(cr, s)] for s in CF}
                conf = float(np.mean([j10(wo[s], wc2[s]) for s in CF])) < bc[0] and float(np.mean([rho(wo[s], wc2[s]) for s in CF])) < bc[1]
            ls = d8 and cstatus[u] == "consistent_with_checked_rules"
            r = summ.loc[u]
            mism["j"] += abs(r["heldout_top10_jaccard_mean"] - jm) > TOL
            mism["r"] += abs(r["heldout_spearman_mean"] - rm) > TOL
            mism["d8"] += bool(r["exceeds_heldout_both"]) != d8
            mism["conf"] += bool(r["confirmation_passed"]) != conf
            mism["lime_success"] += bool(r["lime_success"]) != ls
            d8n += d8
            confn += conf and ls
            lsn += ls
            if conf and ls:
                flows_conf.add(f)
            if kind:
                so, sc = W.get(tk(orow)), W.get(tk(cr))
                if so is None or sc is None:
                    missing += 1
                    continue
                jref = float(np.mean([j10(so, wo[s]) for s in HO]))
                rref = float(np.mean([rho_abs(so, wo[s]) for s in HO]))
                meets = j10(so, sc) <= jref and rho_abs(so, sc) <= rref
                go, gc = G.get(tk(orow)), G.get(tk(cr))
                reliable = go is not None and gc is not None and go <= 1e-2 and gc <= 1e-2
                mism.setdefault("reliable", 0)
                mism["reliable"] += bool(r["shap_pair_reliable"]) != reliable
                d11 = meets and reliable and cstatus[u] == "consistent_with_checked_rules"
                mism["d11"] += bool(r["shap_success"]) != d11
                d11n += d11
                if d11:
                    flows_d11.add(f)
        new_keys = [x for x in planned if x not in a_keys]
        all_new += [(k, x) for x in new_keys if x in W]
        res.update({"planned_identities": len(planned), "planned_present": sum(1 for x in planned if x in W),
                    "reused_from_A": sum(1 for x in planned if x in a_keys), "new": len(new_keys), "missing_entries_for_candidates": missing,
                    "d8": d8n, "lime_success": lsn, "confirmed_lime_success": confn, "flows_with_confirmed_success": len(flows_conf),
                    "d11_successes": d11n if kind else None, "flows_with_d11_success": len(flows_d11) if kind else None,
                    "row_mismatches": mism})
        # Budget-A candidates equal the frozen E0-A summaries
        a_sum = pd.read_csv(arun / f"summary_{name}.csv", float_precision="round_trip").set_index("candidate_uid")
        a_sum = a_sum[a_sum["sample_position"].isin(flows)]
        common = a_sum.index.intersection(summ.index)
        cols = [c for c in ("heldout_top10_jaccard_mean", "heldout_spearman_mean", "heldout_noise_top10_jaccard_min", "exceeds_heldout_both",
                            "lime_success", "confirmation_passed", "shap_top10_jaccard", "shap_spearman_abs_tieaware", "d11_j_ref", "d11_rho_ref",
                            "shap_success", "shap_additivity_gap_cand") if c in a_sum.columns and c in summ.columns]
        diffs = {}
        for c in cols:
            x, y = a_sum.loc[common, c], summ.loc[common, c]
            if x.dtype == bool or y.dtype == bool or c in ("exceeds_heldout_both", "lime_success", "confirmation_passed", "shap_success"):
                diffs[c] = int((x.astype(bool) != y.astype(bool)).sum())
            else:
                diffs[c] = int(((x - y).abs() > TOL).sum())
        res["budget_a_candidates"] = {"in_A_summary": int(len(a_sum)), "in_B_summary": int(len(common)), "column_differences": diffs}
        per_variant[name] = res
        del W, G, m
    rep["variants"] = per_variant
    # 5. re-explain 300 random new entries
    rng = random.Random(20261125)
    pick = rng.sample(all_new, min(300, len(all_new)))
    by_variant = {}
    for k, x in pick:
        by_variant.setdefault(k, set()).add(x)
    ok = n = 0
    for k, keys in by_variant.items():
        name = f"{k[0]}_{k[1]}"
        m = fm.load_final_model(*k)
        feats = m.features
        st = vx.settings_hash(vx.lime_settings(len(feats)))
        kind = {"random_forest": "probability", "xgboost": "log_odds"}.get(k[0])
        stored = {}
        for s in shards:
            with open(s / "explanations_cache.jsonl", "r", encoding="utf-8") as f:
                for ln in f:
                    if f'"variant": "{name}"' in ln:
                        rec = json.loads(ln)
                        if rec["key"] in keys:
                            stored[rec["key"]] = rec["weights"]
        codec = vx.Codec(train_X, feats)
        lex = vx.build_lime_explainer(train_X, codec)
        tex = None
        vecs = {}
        for u in detected[k]["cands"]:
            for row in (X.loc[cflow[u]], crow[u]):
                vecs[vx.vector_key(row, feats)] = row
        for vkey, row in vecs.items():
            for s in PB + CF:
                kk = vx.ExplanationCache.key("lime", m.sha256, m.feature_set, st, s, vkey)
                if kk in keys:
                    n += 1
                    ok += int(vx.lime_weights(lex, codec, m.pipeline, row, s) == stored[kk])
            if kind:
                kk = vx.ExplanationCache.key("treeshap", m.sha256, m.feature_set, kind, None, vkey)
                if kk in keys:
                    if tex is None:
                        tex, _ = vx.build_tree_explainer(k[0], m.pipeline, vx.shap_background(train_X, m.pipeline))
                    ws, _ = vx.shap_weights(k[0], m.pipeline, tex, kind, row.to_frame().T.infer_objects(), feats, return_gaps=True, on_excess="flag")
                    n += 1
                    ok += int(ws[0] == stored[kk])
    ck["reexplained_new_entries_bit_identical"] = f"{ok}/{n}"
    ok_all = (all(ck["pinned_files"].values()) and ck["sample_digest"] and ck["model_hash_ok"] and ok == n and n > 0
              and ck.get("lattice_matches_spec", True)
              and all(v["same_candidate_set"] and v["missing_entries_for_candidates"] == 0 and v["planned_present"] == v["planned_identities"]
                      and not any(v["row_mismatches"].values()) and not any(v["budget_a_candidates"]["column_differences"].values())
                      for v in per_variant.values()))
    rep["audit_ok"] = bool(ok_all)
    (merged / "audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
