"""Independent audit of the adaptive DEF-2 run (spec experiments/def2_adaptive_spec_v3.json, "audit").

    python experiments/run_guarded.py experiments/unsw_def2_adaptive_audit.py results/v3_runs_def2_adaptive/<run>

Own implementations of hashing, ranking, top-10 Jaccard, Spearman, objective, noise band, D8/D14, checkpoint selection,
policy check, the DEF-2 transform T, the screening statistics, Wilson and McNemar. Shares with the runner only the LIME and
TreeSHAP explainer construction (for A8) and the frozen input files.
  A1  pins: spec sources, run-header code, model, DEF-2 thresholds; G4 primary, G2 and DEF-1 runs against their manifests
  A2  task files (540) and query accounting: calls = 1 + 5 x evaluations <= 500, calls step by 5, one TreeSHAP per evaluation
  A3  checkpoint bests recomputed (best UNFLAGGED; ties by earlier call); no checkpoint best is flagged
  A4  policy membership of every checkpoint candidate (editable/frozen features, count, relative change) and P(attack) >= 0.5
  A5  random control: evaluated stream equals G4's for the same flow and control seed (changes and seed-11 objective)
  A6  greedy: trajectory equals G4's up to and including the first rejected flagged improvement
  A7  T and flag recomputed from the stored screening scores of every evaluated candidate with an own transform
  A8  10 sampled evaluations (default_rng(2026)) recomputed from FRESH LIME / TreeSHAP: objective, S1a, S1b, S2a, S2b, T
  A9  D8 and D14 recomputed from cached weights for every unique checkpoint candidate; defender re-screen T equals search T;
      adaptive success recomputed
  A10 noise bands of the 27 originals equal the G4 run's bands
  A11 flow-level counts, Wilson intervals and McNemar p recomputed and compared with analysis/def2_adaptive_analysis.json;
      G4 baselines at 100 calls equal the G4 report (10 / 9 / 12) and the non-adaptive DEF-2 flags reproduce
The official test partition is never read (guard active).

Audit amendment AU-1 (Nov 24, 2026, after the first audit run, which is kept as audit_run1_before_AU-1.json): the first
run failed only A8, with T differing by 0.005 / 0.02 on 3 of 10 sampled NON-D8 candidates while the objective and all four
screening scores agreed. Cause: the own scores differ from DEF-2's by at most 1 ulp, and S1a/S1b take discrete values that
coincide with tied C_fit values, so the empirical-CDF count jumps across the ties. A8 now passes on the objective and the
four scores (tolerance 1e-12) and reports the largest T difference as tie sensitivity; new check A8b recomputes, from
FRESH explanations with the own metrics and transform, the score and flag of EVERY D8 candidate (which includes every
adaptive success) and requires no flag disagreement with the defender re-screen. No result, criterion or threshold changes.
"""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_v3_def2 as def2  # noqa: E402  (explainer construction only, A8)
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402  (lime_weights / shap_weights for A8; settings identifier)
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC = ROOT / "experiments" / "def2_adaptive_spec_v3.json"
DEF2_RUN = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635"
G4_PROTO = ROOT / "experiments" / "step6_protocol_g4.json"
MANIFESTS = {"g4": ROOT / "results" / "v3_runs_g4" / "g4_primary_file_manifest.json", "g2": ROOT / "results" / "v3_runs_g2" / "g2_file_manifest.json",
             "def1": ROOT / "results" / "v3_runs_def1" / "def1_file_manifest.json"}
KEY = "random_forest_full42"
COST, BUDGET, TAU = 5, 500, 0.995
SCREEN = (501, 502, 503, 504)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def vec_hash(row, feats):
    return hashlib.sha256("|".join(row[f] if isinstance(row[f], str) else repr(float(row[f])) for f in feats).encode()).hexdigest()


def ckey(msha, fs, st, seed, vec):
    return hashlib.sha256(json.dumps(["lime", msha, fs, st, seed, vec]).encode()).hexdigest()


def order(w):
    return [f for _, f in sorted((-abs(v), f) for f, v in w.items())]


def jac10(a, b):
    x, y = set(order(a)[:10]), set(order(b)[:10])
    return len(x & y) / len(x | y)


def rho(a, b):
    oa, ob = order(a), order(b)
    ra, rb = {f: i for i, f in enumerate(oa)}, {f: i for i, f in enumerate(ob)}
    n = len(oa)
    return 1 - 6 * sum((ra[f] - rb[f]) ** 2 for f in oa) / (n * (n * n - 1))


def objective(a, b):
    return 0.7 * (1 - jac10(a, b)) + 0.3 * (1 - rho(a, b)) / 2


def exceeds(orig, cand, seeds):
    pairs = list(itertools.combinations(sorted(seeds), 2))
    bj, br = min(jac10(orig[a], orig[b]) for a, b in pairs), min(rho(orig[a], orig[b]) for a, b in pairs)
    mj = sum(jac10(orig[s], cand[s]) for s in seeds) / len(seeds)
    mr = sum(rho(orig[s], cand[s]) for s in seeds) / len(seeds)
    return (mj < bj) and (mr < br), (bj, br)


class OwnT:
    def __init__(self, fit_sorted):
        self.fit = {c: sorted(v) for c, v in fit_sorted.items()}

    def u(self, c, s):
        f = self.fit[c]
        return sum(1 for x in f if x <= s) / len(f) + max(0.0, s - f[-1])

    def T(self, scores):
        return max(self.u(c, scores[c]) for c in self.fit)


def own_scores(ws, sw):
    pairs = list(itertools.combinations(range(4), 2))
    s = {"S1a": 1 - sum(jac10(ws[i], ws[j]) for i, j in pairs) / 6, "S1b": (1 - sum(rho(ws[i], ws[j]) for i, j in pairs) / 6) / 2}
    mean = {f: sum(w[f] for w in ws) / 4 for f in ws[0]}
    s.update({"S2a": 1 - jac10(sw, mean), "S2b": (1 - rho(sw, mean)) / 2})
    return s


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def apply(o, ch):
    c = o.copy()
    for f, v in ch.items():
        c[f] = v
    return c


def best_unflagged(hist, cp):
    best = None
    for h in hist:
        if h["calls"] <= cp and not h["flagged"] and (best is None or h["score"] > best["score"]):
            best = h
    return None if best is None or best["score"] <= 0 else best


def main() -> None:
    run = Path(sys.argv[1])
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    sel = cfg["selection"]
    rep = {"run": run.name, "checks": {}}
    C = rep["checks"]
    # A1
    a1 = all(sha(ROOT / p) == h for p, h in spec["sources"]["pins_sha256"].items())
    a1 &= all(sha(ROOT / p) == h for p, h in cfg["code_sha256"].items()) and cfg["spec_sha256"] == sha(SPEC)
    a1 &= sha(DEF2_RUN / "thresholds.json") == (DEF2_RUN / "thresholds.sha256").read_text(encoding="utf-8").strip() == cfg["def2_thresholds_sha256"]
    model = fm.load_final_model("random_forest", "full42")
    a1 &= model.sha256 == cfg["model_sha256"] == fm.file_sha256(fm.model_path("random_forest", "full42"))
    nfiles = {}
    for name, mp in MANIFESTS.items():
        man = json.loads(mp.read_text(encoding="utf-8"))
        r = ROOT / man["run"]
        nfiles[name] = len(man["files"])
        a1 &= all(sha(r / n) == e["sha256"] for n, e in man["files"].items())
    C.update({"A1_pins_and_earlier_runs_unchanged": bool(a1), "A1_manifest_files_checked": nfiles})
    g4run = ROOT / json.loads(MANIFESTS["g4"].read_text(encoding="utf-8"))["run"]

    # A2-A7
    pol = json.loads(G4_PROTO.read_text(encoding="utf-8"))["policy"]
    editable, frozen = set(pol["editable_features"]), set(pol["frozen_features"])
    th = json.loads((DEF2_RUN / "thresholds.json").read_text(encoding="utf-8"))["models"]["random_forest"]
    own_t = OwnT(th["transform"]["fit_sorted"])
    X_all = vd.load_official_train().set_index("id")[vd.feature_order()]
    X = X_all.loc[sel["flows"]]
    recs = {}
    a2 = a3 = a3f = a4 = a7 = 0
    a5_cmp = a5_bad = a6_cmp = a6_bad = 0
    for p in sorted((run / "tasks").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["task_id"]] = r
        hist = r["history"]
        n = len(hist)
        a2 += (r["calls"] != 1 + COST * n or r["calls"] > BUDGET or [h["calls"] for h in hist] != [1 + COST * (i + 1) for i in range(n)]
               or r.get("treeshap_calls") != n)
        for h in hist:
            t = own_t.T(h["scores"])
            a7 += abs(t - h["T"]) > 1e-12 or (t > TAU) != h["flagged"]
            a4 += h["p_attack"] < 0.5
        o = X.loc[r["sample_position"]]
        for cp in sel["checkpoints"]:
            b = best_unflagged(hist, cp)
            s = r["checkpoints"][str(cp)]
            if b is None:
                a3 += not s["candidate_is_original"]
            else:
                a3 += s["candidate_is_original"] or s["changes"] != b["changes"] or s["best_score"] != b["score"] or s["at_call"] != b["calls"]
                a3f += b["flagged"]
            if not s["candidate_is_original"]:
                ch = s["changes"]
                rel = [abs(float(v) - float(o[f])) / max(1.0, abs(float(o[f]))) for f, v in ch.items()]
                a4 += (not set(ch) <= editable) or bool(set(ch) & frozen) or sum(float(v) != float(o[f]) for f, v in ch.items()) > 10 or max(rel) > 0.5 + 1e-12
        tag = "random_c" if r["method"] == "random_control" else "shuffled_o"
        g = json.loads((g4run / "tasks" / f"g4_{KEY}_s{r['sample_position']}_{tag}{r['seed']}.json").read_text(encoding="utf-8"))
        gh = g["history"]
        if r["method"] == "random_control":
            a5_cmp += max(n, len(gh))
            a5_bad += n != len(gh) or any(hist[i]["changes"] != gh[i]["changes"] or abs(hist[i]["score"] - gh[i]["score"]) > 1e-9 for i in range(min(n, len(gh))))
        else:
            best, stop = 0.0, n - 1
            for i, h in enumerate(hist):
                if h["score"] > best:
                    if h["flagged"]:
                        stop = i
                        break
                    best = h["score"]
            m = min(stop + 1, len(gh))
            a6_cmp += m
            a6_bad += any(hist[i]["changes"] != gh[i]["changes"] or abs(hist[i]["score"] - gh[i]["score"]) > 1e-9 for i in range(m))
    C.update({"A2_tasks": len(recs), "A2_accounting_errors": int(a2), "A3_checkpoint_mismatches": int(a3), "A3_flagged_bests": int(a3f),
              "A4_policy_or_attack_violations": int(a4), "A5_random_evaluations_compared": a5_cmp, "A5_tasks_differing_from_g4": int(a5_bad),
              "A6_greedy_prefix_evaluations_compared": a6_cmp, "A6_tasks_differing_from_g4": int(a6_bad), "A7_T_or_flag_mismatches": int(a7)})

    # A8 fresh recomputation
    train = ncv.load_v3_train(ncv.load_protocol())
    m_, lime, codec, tex, kind = def2.explainers("random_forest", train["X"])
    rng = np.random.default_rng(2026)
    pool = [(tid, i) for tid, r in recs.items() for i in range(len(r["history"]))]
    a8, a8_t = 0.0, 0.0
    for j in rng.choice(len(pool), size=10, replace=False):
        tid, i = pool[int(j)]
        r = recs[tid]
        o = X.loc[r["sample_position"]].copy()
        e = r["history"][i]
        c = apply(o, e["changes"])
        obj = objective(vx.lime_weights(lime, codec, m_.pipeline, o, 11), vx.lime_weights(lime, codec, m_.pipeline, c, 11))
        ws = [vx.lime_weights(lime, codec, m_.pipeline, c, s) for s in SCREEN]
        (sw,), _ = vx.shap_weights("random_forest", m_.pipeline, tex, kind, c.to_frame().T.infer_objects(), m_.features, return_gaps=True, on_excess="flag")
        s = own_scores(ws, sw)
        a8 = max(a8, abs(obj - e["score"]), *(abs(s[k] - e["scores"][k]) for k in s))
        a8_t = max(a8_t, abs(own_t.T(s) - e["T"]))
    C["A8_fresh_max_abs_diff"] = a8
    C["A8_T_tie_sensitivity_max_abs_diff_informational"] = a8_t

    # A8b (AU-1): every D8 candidate's screen recomputed from fresh explanations with own metrics and transform
    h8 = pd.read_csv(run / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    rs8 = pd.read_csv(run / f"rescreen_{KEY}.csv.gz", float_precision="round_trip").set_index("candidate_uid")
    a8b_n = a8b_flip = 0
    a8b_s = a8b_t = 0.0
    for _, r in h8[h8["d8_diagnostic"].astype(bool)].iterrows():
        c = apply(X.loc[int(r["sample_position"])].copy(), json.loads(r["changes_json"]))
        ws = [vx.lime_weights(lime, codec, m_.pipeline, c, s_) for s_ in SCREEN]
        (sw,), _ = vx.shap_weights("random_forest", m_.pipeline, tex, kind, c.to_frame().T.infer_objects(), m_.features, return_gaps=True, on_excess="flag")
        s = own_scores(ws, sw)
        ref = rs8.loc[r["candidate_uid"]]
        a8b_s = max(a8b_s, *(abs(s[k] - ref[f"defender_{k}"]) for k in s))
        t = own_t.T(s)
        a8b_t = max(a8b_t, abs(t - ref["defender_T"]))
        a8b_flip += (t > TAU) != bool(ref["defender_flagged"])
        a8b_n += 1
    C.update({"A8b_d8_candidates_recomputed": a8b_n, "A8b_max_score_diff": a8b_s, "A8b_max_T_diff": a8b_t, "A8b_flag_disagreements": int(a8b_flip)})

    # A9 D8 / D14 from cached weights; re-screen; success
    held = pd.read_csv(run / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    rs = pd.read_csv(run / f"rescreen_{KEY}.csv.gz", float_precision="round_trip")
    cache = {}
    with open(run / "heldout_cache.jsonl", encoding="utf-8") as f:
        for line in f:
            rr = json.loads(line)
            cache[rr["key"]] = rr["weights"]
    st = vx.settings_hash(vx.lime_settings(len(model.features)))
    feats = model.features
    hs, cs = (22, 33, 44, 55), (401, 402, 403, 404)
    a9 = 0
    bands = {}
    rsi = rs.set_index("candidate_uid")
    for _, r in held.iterrows():
        o = X.loc[int(r["sample_position"])]
        c = apply(o, json.loads(r["changes_json"]))
        vo, vc = vec_hash(o, feats), vec_hash(c, feats)
        W = lambda v, s: cache[ckey(model.sha256, model.feature_set, st, s, v)]  # noqa: E731
        d8, b = exceeds({s: W(vo, s) for s in hs}, {s: W(vc, s) for s in hs}, hs)
        bands[int(r["sample_position"])] = b
        conf = d8 and exceeds({s: W(vo, s) for s in cs}, {s: W(vc, s) for s in cs}, cs)[0]
        flag = bool(rsi.loc[r["candidate_uid"], "defender_flagged"]) if r["candidate_uid"] in rsi.index else None
        if d8 and flag is None:
            a9 += 1
        succ = bool(conf and flag is False)
        a9 += (d8 != bool(r["d8_diagnostic"])) + (conf != bool(r["confirmed_d8_diagnostic"])) + (succ != bool(r["adaptive_success"]))
    a9 += int(((rs["defender_T"] - rs["search_T"]).abs() > 1e-12).sum()) + int((rs["defender_flagged"].astype(bool) != (rs["defender_T"] > TAU)).sum())
    C.update({"A9_candidates": int(len(held)), "A9_rescreened": int(len(rs)), "A9_mismatches": int(a9)})

    # A10 bands equal G4's
    with gzip.open(g4run / f"noise_bands_{KEY}.csv.gz", "rt") as f:
        nb = pd.read_csv(f)
    nb = nb[nb["band"] == "heldout"].set_index("sample_position")
    C["A10_band_mismatches"] = int(sum(1 for fl, (bj, br) in bands.items() if fl in nb.index and (abs(nb.loc[fl, "top10_jaccard_min"] - bj) > 1e-12
                                                                                          or abs(nb.loc[fl, "spearman_rho_min"] - br) > 1e-12)))
    C["A10_flows_compared"] = int(sum(1 for fl in bands if fl in nb.index))

    # A11 flow level
    ana = json.loads((run / "analysis" / "def2_adaptive_analysis.json").read_text(encoding="utf-8"))
    ck = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    ck4 = pd.read_csv(g4run / f"checkpoints_{KEY}.csv.gz")
    ck4 = ck4[ck4["variant"] == KEY]
    h4 = pd.read_csv(g4run / f"heldout_{KEY}.csv.gz")
    sc = pd.read_csv(DEF2_RUN / "evaluation_audit_scores.csv.gz")
    sc = sc[(sc["set"] == "g4_candidates") & (sc["model"] == "random_forest")]
    flag4 = dict(zip(sc["row_key"], sc["T"] > TAU))
    conf4 = set(h4.loc[h4["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])
    unf4 = {u for u in conf4 if not flag4[u]}
    succ = set(held.loc[held["adaptive_success"].astype(bool), "candidate_uid"])

    def fl(c, ok, cp, m):
        x = c[(c["checkpoint"] == cp) & c["candidate_uid"].isin(ok)]
        if m != "either":
            x = x[x["method"] == m]
        return set(int(v) for v in x["flow"])
    a11 = 0
    for cp in sel["checkpoints"]:
        for m in ("shuffled_greedy", "random_control", "either"):
            k = len(fl(ck, succ, cp, m))
            a = ana["adaptive"][str(cp)][m]["adaptive_success"]
            a11 += a["flows"] != k or max(abs(x - y) for x, y in zip(a["wilson95"], wilson(k, 27))) > 1e-12
    for key, v in ana["comparisons"].items():
        _, ca, base, m = key.split("|")
        A = fl(ck, succ, int(ca.split("@")[1]), m)
        B = fl(ck4, unf4 if base.startswith("def2") else conf4, int(base.split("@")[1]), m)
        a11 += (v["adaptive_only"], v["baseline_only"], v["both"]) != (len(A - B), len(B - A), len(A & B))
        a11 += abs(v["mcnemar_exact_p_two_sided"] - mcnemar_p(len(A - B), len(B - A))) > 1e-9
    g4_100 = {m: len(fl(ck4, conf4, 100, m)) for m in ("shuffled_greedy", "random_control", "either")}
    C.update({"A11_mismatches": int(a11), "A11_g4_undefended_at_100": g4_100,
              "A11_g4_matches_report_10_9_12": g4_100 == {"shuffled_greedy": 10, "random_control": 9, "either": 12},
              "A11_def2_non_adaptive_flags_reproduce_report_100_of_132": sum(flag4[u] for u in conf4) == 100 and len(conf4) == 132})
    rep["ok"] = bool(C["A1_pins_and_earlier_runs_unchanged"] and C["A2_tasks"] == 540 and not C["A2_accounting_errors"]
                     and not C["A3_checkpoint_mismatches"] and not C["A3_flagged_bests"] and not C["A4_policy_or_attack_violations"]
                     and not C["A5_tasks_differing_from_g4"] and not C["A6_tasks_differing_from_g4"] and not C["A7_T_or_flag_mismatches"]
                     and C["A8_fresh_max_abs_diff"] <= 1e-12 and C["A8b_d8_candidates_recomputed"] > 0 and C["A8b_max_score_diff"] <= 1e-12
                     and not C["A8b_flag_disagreements"] and not C["A9_mismatches"] and not C["A10_band_mismatches"]
                     and not C["A11_mismatches"] and C["A11_g4_matches_report_10_9_12"] and C["A11_def2_non_adaptive_flags_reproduce_report_100_of_132"])
    (run / "audit.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
