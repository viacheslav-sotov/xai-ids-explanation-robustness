"""Independent audit of a DEF-2-U run (spec experiments/def2u_spec_v3.json, "audit").

    python experiments/run_guarded.py experiments/unsw_def2u_audit.py results/v3_runs_def2u/<run>

Own implementations of hashing, ranking, top-10 Jaccard, Spearman, objective, noise band, D8/D14, empirical-CDF transform,
PAC order statistic (exact binomial), checkpoint selection, policy check, Wilson and McNemar. Shares with the runner only
the LIME / TreeSHAP explainer construction (for fresh recomputation) and the frozen input files.
  U1  pins: spec, code hashes recorded in run_config and the search manifest, model, DEF-2 thresholds and parts; earlier
      runs (G4, G2, DEF-1, DEF-2-A, DISC-1) against their file manifests
  U2  separation: attacker module imports and literals (static); attacker parts disjoint from the defender's C_fit, C_cal, V
      (ids, duplicate groups, vectors), from the 27 flows and the excluded set; attacker seeds disjoint from all study seeds
  U3  substitute: transform and tau' recomputed from the stored attacker calibration scores; 10 calibration alerts
      (default_rng(2026)) re-scored from FRESH LIME with own metrics
  U4  task files (540): accounting (calls = 1 + 5 x evaluations <= budget, no TreeSHAP, 4 substitute LIME per evaluation);
      T' and flag' of every evaluation recomputed from its stored scores; checkpoint bests recomputed (best substitute-
      unflagged, ties by earlier call); no checkpoint best is substitute-flagged; policy membership and P(attack) >= 0.5
  U5  random control: evaluated stream equals G4's for the same flow and control seed; greedy: trajectory equals G4's up to
      and including the first rejected substitute-flagged improvement
  U6  10 sampled evaluations (default_rng(2026)) recomputed from FRESH LIME: objective, S1a, S1b
  U7  D8 / D14 recomputed from cached weights for every unique candidate; deployed screen recomputed from FRESH explanations
      with own metrics and the frozen DEF-2 transform for every D8 candidate (no flag disagreement allowed) and 20 random
      others (T differences reported as tie sensitivity, DEF-2-A amendment AU-1 rule adopted in advance); success recomputed
  U8  noise bands of the 27 originals equal the G4 run's bands
  U9  flow counts per checkpoint, Wilson intervals, baselines and McNemar p recomputed against analysis.json
The official test partition is never read (guard active).
"""
from __future__ import annotations

import ast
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
from experiments import unsw_v3_def2 as def2  # noqa: E402  (explainer construction and eligibility pools only)
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402  (lime_weights / shap_weights; settings identifier)
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC = ROOT / "experiments" / "def2u_spec_v3.json"
ATTACKER = ROOT / "experiments" / "def2u_attacker.py"
DEF2_RUN = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635"
G4_PROTO = ROOT / "experiments" / "step6_protocol_g4.json"
MANIFESTS = {"g4": "results/v3_runs_g4/g4_primary_file_manifest.json", "g2": "results/v3_runs_g2/g2_file_manifest.json",
             "def1": "results/v3_runs_def1/def1_file_manifest.json", "d2a": "results/v3_runs_def2_adaptive/d2a_file_manifest.json",
             "disc1": "results/v3_runs_disc1/disc1_file_manifest.json"}
KEY = "random_forest_full42"
COST, TAU_DEPLOYED = 5, 0.995
ATT_SEEDS, DEF_SEEDS = (701, 702, 703, 704), (501, 502, 503, 504)
STUDY_SEEDS = {11, *range(22, 56, 11), 66, 77, *range(101, 111), *range(201, 211), *range(301, 306), *range(311, 346), *range(401, 446),
               *range(501, 515), *range(601, 605), *range(9001, 9011)}
ALLOWED_IMPORTS = {"__future__", "argparse", "hashlib", "json", "sys", "time", "datetime", "pathlib", "typing", "numpy", "pandas", "scipy.stats",
                   "experiments", "src.unsw"}
ALLOWED_FROM = {"experiments": {"unsw_nested_cv", "unsw_step6_g4", "unsw_step6_runner", "unsw_targeted_spoofing", "unsw_v3_g1", "unsw_v3_g4"},
                "src.unsw": {"v3_data", "v3_explain", "v3_final_models"}}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"))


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


def s1(ws):
    pairs = list(itertools.combinations(range(len(ws)), 2))
    return {"S1a": 1 - sum(jac10(ws[i], ws[j]) for i, j in pairs) / len(pairs),
            "S1b": (1 - sum(rho(ws[i], ws[j]) for i, j in pairs) / len(pairs)) / 2}


def own_deployed_scores(ws, sw):
    s = s1(ws)
    mean = {f: sum(w[f] for w in ws) / 4 for f in ws[0]}
    s.update({"S2a": 1 - jac10(sw, mean), "S2b": (1 - rho(sw, mean)) / 2})
    return s


class OwnT:
    def __init__(self, fit):
        self.fit = {c: sorted(v) for c, v in fit.items()}

    def u(self, c, s):
        f = self.fit[c]
        return sum(1 for x in f if x <= s) / len(f) + max(0.0, s - f[-1])

    def T(self, scores):
        return max(self.u(c, scores[c]) for c in self.fit)


def own_pac_k(n, alpha, delta):
    p = 1 - alpha
    for k in range(1, n + 1):
        tail = sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))
        if tail <= delta:
            return k
    return None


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


def tb(s):
    return s.astype(str).str.lower() == "true"


def static_separation(path: Path = ATTACKER) -> dict:
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in ALLOWED_FROM:
                bad += [f"{mod}.{a.name}" for a in node.names if a.name not in ALLOWED_FROM[mod]]
            elif mod not in ALLOWED_IMPORTS:
                bad.append(mod)
    guard = next(n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "FORBIDDEN_PATH_PARTS" for t in n.targets))
    in_guard = {id(n) for n in ast.walk(guard)}
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in in_guard]
    nums = {v for v in consts if isinstance(v, int) and not isinstance(v, bool)}
    strs = [v for v in consts if isinstance(v, str)]
    defender_seed_literals = sorted(nums & set(range(501, 515)))
    # defender file names may appear only in the guard's own forbidden list; docstrings are prose
    docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))}
    marks = ("thresholds.json", "thresholds.sha256", "parts.sha256", "parts.json", "v3_runs_def2/", "v3_runs_def2\\", "v3_runs_def2_adaptive",
             "def2_20261120")
    path_literals = [v for v in strs if v not in docs and any(x in v.replace("attacker_parts.json", "") for x in marks)]
    return {"disallowed_imports": bad, "defender_seed_literals": defender_seed_literals, "defender_path_literals": path_literals}


def main() -> None:
    run = Path(sys.argv[1]).resolve()
    spec = read_json(SPEC)
    cfg = read_json(run / "run_config.json")
    sel = cfg["selection"]
    rep = {"run": run.name, "smoke": bool(sel.get("smoke")), "checks": {}}
    C = rep["checks"]
    model = fm.load_final_model("random_forest", "full42")
    feats = model.features

    # U1 pins
    man = read_json(run / "search_manifest.json")
    sub = read_json(run / "substitute.json")
    u1 = cfg["spec_sha256"] == sha(SPEC) and all(sha(ROOT / p) == h for p, h in cfg["code_sha256"].items())
    u1 &= man["attacker_code_sha256"] == sub["attacker_code_sha256"] == sha(ATTACKER)
    u1 &= sha(run / "search_manifest.json") == (run / "search_manifest.sha256").read_text(encoding="utf-8").strip()
    u1 &= man["substitute_sha256"] == sha(run / "substitute.json") == (run / "substitute.sha256").read_text(encoding="utf-8").strip()
    u1 &= man["attacker_parts_sha256"] == cfg["attacker_parts_sha256"] == sha(run / "attacker_parts.json")
    u1 &= all(sha(run / "tasks" / f"{t}.json") == h for t, h in man["tasks"].items())
    u1 &= model.sha256 == cfg["model_sha256"] == fm.file_sha256(fm.model_path("random_forest", "full42"))
    u1 &= sha(DEF2_RUN / "thresholds.json") == (DEF2_RUN / "thresholds.sha256").read_text(encoding="utf-8").strip()
    u1 &= sha(DEF2_RUN / "parts.json") == (DEF2_RUN / "parts.sha256").read_text(encoding="utf-8").strip()
    nfiles = {}
    for name, mp in MANIFESTS.items():
        m = read_json(ROOT / mp)
        r = ROOT / m["run"]
        nfiles[name] = len(m["files"])
        u1 &= all(sha(r / n) == e["sha256"] for n, e in m["files"].items())
    C.update({"U1_pins_and_earlier_runs_unchanged": bool(u1), "U1_manifest_files_checked": nfiles})
    g4run = ROOT / read_json(ROOT / MANIFESTS["g4"])["run"]

    # U2 separation
    st = static_separation()
    ap = read_json(run / "attacker_parts.json")["parts"]
    dp = read_json(DEF2_RUN / "parts.json")["parts"]
    protocol, v3, df, split, sample = def2.load_context()
    info = split["info"].set_index("id")
    x_ids = set(sample["id"].astype(int)) | set(v3["attack_sample"]["excluded_v2_pilot_official_ids"]) | {int(def2.TRANSFER_FLOW)}
    u2 = {}
    for g in ("A", "N"):
        d_ids = {int(i) for p in dp[f"random_forest|{g}"].values() for i in p["ids"]}
        d_vec = {v for p in dp[f"random_forest|{g}"].values() for v in p["vector_sha256"]}
        a_ids = {int(i) for p in ap[g].values() for i in p["ids"]}
        a_vec = {v for p in ap[g].values() for v in p["vector_sha256"]}
        d_grp, a_grp = set(info.loc[sorted(d_ids), "group_id"]), set(info.loc[sorted(a_ids), "group_id"])
        x_grp = set(info.loc[sorted(i for i in x_ids if i in info.index), "group_id"])
        u2[g] = {"ids": not (a_ids & d_ids), "groups": not (a_grp & d_grp), "vectors": not (a_vec & d_vec), "not_X": not (a_ids & x_ids),
                 "not_X_groups": not (a_grp & x_grp), "fit_cal_disjoint": not (set(ap[g]["c_fit"]["ids"]) & set(ap[g]["c_cal"]["ids"])),
                 "one_per_group": len(a_grp) == len(a_ids)}
        val_ids = set(split["info"]["id"].to_numpy()[split["validation"]])
        u2[g]["validation_side"] = a_ids <= val_ids
        alert = model.predict_attack_proba(df.set_index("id").loc[sorted(a_ids), vd.feature_order()]) >= fm.DECISION_THRESHOLD
        u2[g]["all_rf_alerts"] = bool(alert.all())
        u2[g]["label_matches_group"] = bool((df.set_index("id").loc[sorted(a_ids), "label"] == (1 if g == "A" else 0)).all())
    seeds_ok = not (set(ATT_SEEDS) | {7701}) & STUDY_SEEDS and tuple(sub["seeds"]) == ATT_SEEDS and sel["draw_seed"] == 7701
    C.update({"U2_static": st, "U2_disjointness": u2, "U2_seeds_disjoint": bool(seeds_ok),
              "U2_ok": not st["disallowed_imports"] and not st["defender_seed_literals"] and not st["defender_path_literals"]
              and all(all(v for v in d.values()) for d in u2.values()) and seeds_ok})

    # U3 substitute
    fit = {c: [sub["scores"][f"{g}|c_fit"][i][c] for g in ("A", "N") for i in sub["scores"][f"{g}|c_fit"]] for c in ("S1a", "S1b")}
    own = OwnT(fit)
    taus = {}
    for g in ("A", "N"):
        t = sorted(own.T(s) for s in sub["scores"][f"{g}|c_cal"].values())
        k = own_pac_k(len(t), sub["alpha"], sub["delta_per_group"])
        taus[g] = t[k - 1]
    tau_s = max(taus.values())
    ids_ok = all(sorted(int(i) for i in sub["scores"][f"{g}|{p}"]) == sorted(int(i) for i in ap[g][p]["ids"]) for g in ("A", "N") for p in ("c_fit", "c_cal"))
    sizes_ok = all(len(ap[g][p]["ids"]) == n for g in ("A", "N") for p, n in zip(("c_fit", "c_cal"), (12, 20) if sel.get("smoke") else (100, 199)))
    train = ncv.load_v3_train(ncv.load_protocol())
    m_, lime, codec, tex, kind = def2.explainers("random_forest", train["X"])
    X_all = vd.load_official_train().set_index("id")[vd.feature_order()]
    rng = np.random.default_rng(2026)
    allcal = [(f"{g}|{p}", i) for g in ("A", "N") for p in ("c_fit", "c_cal") for i in sub["scores"][f"{g}|{p}"]]
    u3_fresh = 0.0
    for j in rng.choice(len(allcal), size=min(10, len(allcal)), replace=False):
        part, i = allcal[int(j)]
        ws = [vx.lime_weights(lime, codec, m_.pipeline, X_all.loc[int(i)], s) for s in ATT_SEEDS]
        f = s1(ws)
        u3_fresh = max(u3_fresh, *(abs(f[c] - sub["scores"][part][i][c]) for c in f))
    C.update({"U3_tau_recomputed": tau_s, "U3_tau_stored": sub["tau"], "U3_tau_equal": abs(tau_s - sub["tau"]) <= 1e-12,
              "U3_group_taus": {g: abs(taus[g] - sub["thresholds"][g]["tau"]) <= 1e-12 for g in taus}, "U3_ids_and_sizes": bool(ids_ok and sizes_ok),
              "U3_fresh_max_abs_diff": u3_fresh, "U3_calibration_lime_calls": sub["lime_calls"]})

    # U4 / U5 tasks
    pol = read_json(G4_PROTO)["policy"]
    editable, frozen = set(pol["editable_features"]), set(pol["frozen_features"])
    X = X_all.loc[sel["flows"]]
    recs = {}
    u4 = u4t = u4c = u4cf = u4p = 0
    u5r_cmp = u5r_bad = u5g_cmp = u5g_bad = 0
    for tid in man["tasks"]:
        r = read_json(run / "tasks" / f"{tid}.json")
        recs[tid] = r
        if "history" not in r:
            continue
        hist, n = r["history"], len(r["history"])
        a = r["accounting"]
        u4 += (r["calls"] != 1 + COST * n or r["calls"] > sel["budget"] or [h["calls"] for h in hist] != [1 + COST * (i + 1) for i in range(n)]
               or a["treeshap_calls"] != 0 or a["lime_substitute_screen"] != 4 * n or a["lime_objective"] != 1 + n or a["lime_calls"] != r["calls"]
               or a["substitute_screenings"] != n)
        for h in hist:
            t = own.T(h["scores"])
            u4t += abs(t - h["T"]) > 1e-12 or (t > sub["tau"]) != h["flagged"] or set(h["scores"]) != {"S1a", "S1b"}
            u4p += h["p_attack"] < 0.5
        o = X.loc[r["sample_position"]]
        for cp in sel["checkpoints"]:
            b = best_unflagged(hist, cp)
            s = r["checkpoints"][str(cp)]
            if b is None:
                u4c += not s["candidate_is_original"]
            else:
                u4c += s["candidate_is_original"] or s["changes"] != b["changes"] or s["best_score"] != b["score"] or s["at_call"] != b["calls"]
                u4cf += b["flagged"]
            if not s["candidate_is_original"]:
                ch = s["changes"]
                rel = [abs(float(v) - float(o[f])) / max(1.0, abs(float(o[f]))) for f, v in ch.items()]
                u4p += (not set(ch) <= editable) or bool(set(ch) & frozen) or sum(float(v) != float(o[f]) for f, v in ch.items()) > 10 or max(rel) > 0.5 + 1e-12
        if sel.get("smoke"):
            continue
        tag = "random_c" if r["method"] == "random_control" else "shuffled_o"
        gh = read_json(g4run / "tasks" / f"g4_{KEY}_s{r['sample_position']}_{tag}{r['seed']}.json")["history"]
        if r["method"] == "random_control":
            m = min(n, len(gh))  # both streams have 99 evaluations (G4: 100 calls at cost 1; DEF-2-U: 500 calls at cost 5)
            u5r_cmp += m
            u5r_bad += n != len(gh) or any(hist[i]["changes"] != gh[i]["changes"] or abs(hist[i]["score"] - gh[i]["score"]) > 1e-9 for i in range(m))
        else:
            best, stop = 0.0, n - 1
            for i, h in enumerate(hist):
                if h["score"] > best:
                    if h["flagged"]:
                        stop = i
                        break
                    best = h["score"]
            m = min(stop + 1, len(gh), n)
            u5g_cmp += m
            u5g_bad += any(hist[i]["changes"] != gh[i]["changes"] or abs(hist[i]["score"] - gh[i]["score"]) > 1e-9 for i in range(m))
    C.update({"U4_tasks": len(recs), "U4_accounting_errors": int(u4), "U4_substitute_T_or_flag_mismatches": int(u4t),
              "U4_checkpoint_mismatches": int(u4c), "U4_substitute_flagged_bests": int(u4cf), "U4_policy_or_attack_violations": int(u4p),
              "U5_random_evaluations_compared": u5r_cmp, "U5_random_tasks_differing_from_g4": int(u5r_bad),
              "U5_greedy_prefix_evaluations_compared": u5g_cmp, "U5_greedy_tasks_differing_from_g4": int(u5g_bad)})

    # U6 fresh evaluations
    pool = [(tid, i) for tid, r in recs.items() for i in range(len(r.get("history", [])))]
    u6 = 0.0
    for j in rng.choice(len(pool), size=min(10, len(pool)), replace=False) if pool else []:
        tid, i = pool[int(j)]
        r = recs[tid]
        o = X.loc[r["sample_position"]].copy()
        e = r["history"][i]
        c = apply(o, e["changes"])
        obj = objective(vx.lime_weights(lime, codec, m_.pipeline, o, 11), vx.lime_weights(lime, codec, m_.pipeline, c, 11))
        f = s1([vx.lime_weights(lime, codec, m_.pipeline, c, s) for s in ATT_SEEDS])
        u6 = max(u6, abs(obj - e["score"]), *(abs(f[k] - e["scores"][k]) for k in f))
    C["U6_fresh_max_abs_diff"] = u6

    # U7 D8 / D14 / deployed screen / success
    held = pd.read_csv(run / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    for col in ("d8_diagnostic", "confirmed_d8_diagnostic", "deployed_flagged", "transfer_success"):
        held[col] = tb(held[col])
    ds = pd.read_csv(run / f"deployed_screen_{KEY}.csv.gz", float_precision="round_trip").set_index("candidate_uid")
    ds["deployed_flagged"] = tb(ds["deployed_flagged"])
    cache = {}
    with open(run / "heldout_cache.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            cache[rr["key"]] = rr["weights"]
    stg = vx.settings_hash(vx.lime_settings(len(feats)))
    hs, cs = (22, 33, 44, 55), (401, 402, 403, 404)
    dth = read_json(DEF2_RUN / "thresholds.json")["models"]["random_forest"]
    dT = OwnT(dth["transform"]["fit_sorted"])
    u7 = 0
    bands = {}
    for _, r in held.iterrows():
        o = X.loc[int(r["sample_position"])]
        c = apply(o, json.loads(r["changes_json"]))
        vo, vc = vec_hash(o, feats), vec_hash(c, feats)
        W = lambda v, s: cache[ckey(model.sha256, model.feature_set, stg, s, v)]  # noqa: E731
        d8, b = exceeds({s: W(vo, s) for s in hs}, {s: W(vc, s) for s in hs}, hs)
        bands[int(r["sample_position"])] = b
        conf = d8 and exceeds({s: W(vo, s) for s in cs}, {s: W(vc, s) for s in cs}, cs)[0]
        flag = bool(ds.loc[r["candidate_uid"], "deployed_flagged"])
        u7 += (d8 != r["d8_diagnostic"]) + (conf != r["confirmed_d8_diagnostic"]) + ((conf and not flag) != r["transfer_success"])
    u7 += int(set(ds.index) != set(held["candidate_uid"]))
    u7 += int((ds["deployed_flagged"] != (ds["deployed_T"] > TAU_DEPLOYED)).sum())

    def fresh_deployed(uid):
        r = held.set_index("candidate_uid").loc[uid]
        c = apply(X.loc[int(r["sample_position"])].copy(), json.loads(r["changes_json"]))
        ws = [vx.lime_weights(lime, codec, m_.pipeline, c, s) for s in DEF_SEEDS]
        (sw,), _ = vx.shap_weights("random_forest", m_.pipeline, tex, kind, c.to_frame().T.infer_objects(), m_.features, return_gaps=True, on_excess="flag")
        return own_deployed_scores(ws, sw)
    d8u = sorted(held.loc[held["d8_diagnostic"], "candidate_uid"])
    others = sorted(set(held["candidate_uid"]) - set(d8u))
    samp = sorted(np.random.default_rng(2027).choice(others, size=min(20, len(others)), replace=False).tolist()) if others else []
    u7s = u7t_d8 = u7t_other = 0.0
    u7flip = 0
    for uid in d8u + samp:
        s = fresh_deployed(uid)
        ref = ds.loc[uid]
        u7s = max(u7s, *(abs(s[k] - ref[f"deployed_{k}"]) for k in s))
        t = dT.T(s)
        if uid in d8u:
            u7t_d8 = max(u7t_d8, abs(t - ref["deployed_T"]))
            u7flip += (t > TAU_DEPLOYED) != bool(ref["deployed_flagged"])
        else:
            u7t_other = max(u7t_other, abs(t - ref["deployed_T"]))
    C.update({"U7_candidates": int(len(held)), "U7_mismatches": int(u7), "U7_d8_rescored_fresh": len(d8u), "U7_others_rescored_fresh": len(samp),
              "U7_max_score_diff": u7s, "U7_d8_max_T_diff": u7t_d8, "U7_d8_flag_disagreements": int(u7flip),
              "U7_others_T_tie_sensitivity_informational": u7t_other})

    # U8 bands
    with gzip.open(g4run / f"noise_bands_{KEY}.csv.gz", "rt") as fh:
        nb = pd.read_csv(fh)
    nb = nb[nb["band"] == "heldout"].set_index("sample_position")
    C["U8_band_mismatches"] = int(sum(1 for fl, (bj, br) in bands.items() if fl in nb.index and (abs(nb.loc[fl, "top10_jaccard_min"] - bj) > 1e-12
                                                                                          or abs(nb.loc[fl, "spearman_rho_min"] - br) > 1e-12)))
    C["U8_flows_compared"] = int(sum(1 for fl in bands if fl in nb.index))

    # U9 flow level
    ana = read_json(run / "analysis.json")
    ck = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    n = len(sel["flows"])
    succ = set(held.loc[held["transfer_success"], "candidate_uid"])

    def fl(c, ok, cp):
        return set(int(v) for v in c.loc[(c["checkpoint"] == cp) & c["candidate_uid"].isin(ok), "flow"])
    u9 = 0
    for cp in sel["checkpoints"]:
        k = len(fl(ck, succ, cp))
        a = ana["per_checkpoint"][str(cp)]
        u9 += a["transfer_success_flows"] != k or max(abs(x - y) for x, y in zip(a["transfer_success_wilson95"], wilson(k, n))) > 1e-4
    S = fl(ck, succ, max(sel["checkpoints"]))
    u9 += ana["primary"]["transfer_success_flows"] != len(S)
    base_ok = None
    if not sel.get("smoke"):
        ck4 = pd.read_csv(g4run / f"checkpoints_{KEY}.csv.gz")
        ck4 = ck4[ck4["variant"] == KEY]
        h4 = pd.read_csv(g4run / f"heldout_{KEY}.csv.gz")
        conf4 = set(h4.loc[tb(h4["confirmed_d8_diagnostic"]), "candidate_uid"])
        sc = pd.read_csv(DEF2_RUN / "evaluation_audit_scores.csv.gz")
        sc = sc[(sc["set"] == "g4_candidates") & (sc["model"] == "random_forest")]
        unf4 = conf4 & set(sc.loc[~(sc["T"] > TAU_DEPLOYED), "row_key"])
        g2run = ROOT / read_json(ROOT / MANIFESTS["g2"])["run"]
        ck2, h2 = pd.read_csv(g2run / f"checkpoints_{KEY}.csv.gz"), pd.read_csv(g2run / f"heldout_{KEY}.csv.gz")
        conf2 = set(h2.loc[tb(h2["confirmed_d8_diagnostic"]), "candidate_uid"])
        darun = ROOT / read_json(ROOT / MANIFESTS["d2a"])["run"]
        cka, ha = pd.read_csv(darun / f"checkpoints_{KEY}.csv.gz"), pd.read_csv(darun / f"heldout_{KEY}.csv.gz")
        sa = set(ha.loc[tb(ha["adaptive_success"]), "candidate_uid"])
        B = {"vs_G4_at_100_equal_candidates": fl(ck4, conf4, 100), "vs_DEF2_nonadaptive": fl(ck4, unf4, 100),
             "vs_DEF2A_at_500_equal_candidates_and_LIME": fl(cka, sa, 500), "vs_G2_at_300": fl(ck2, conf2, 300)}
        base_ok = [len(B[k]) for k in ("vs_G4_at_100_equal_candidates", "vs_G2_at_300", "vs_DEF2_nonadaptive", "vs_DEF2A_at_500_equal_candidates_and_LIME")] == [12, 11, 6, 7]
        for name, Bs in B.items():
            v = ana["comparisons"][name]
            u9 += (v["baseline_only"], v["def2u_only"], v["both"]) != (len(Bs - S), len(S - Bs), len(Bs & S))
            u9 += abs(v["mcnemar_exact_p"] - mcnemar_p(len(Bs - S), len(S - Bs))) > 1e-12
    C.update({"U9_mismatches": int(u9), "U9_primary_flows": len(S), "U9_primary_wilson95": wilson(len(S), n),
              "U9_baselines_reproduce_12_11_6_7": base_ok})
    tol = 1e-12
    rep["ok"] = bool(C["U1_pins_and_earlier_runs_unchanged"] and C["U2_ok"] and C["U3_tau_equal"] and all(C["U3_group_taus"].values())
                     and C["U3_ids_and_sizes"] and C["U3_fresh_max_abs_diff"] <= tol and C["U4_tasks"] == len(man["tasks"])
                     and not C["U4_accounting_errors"] and not C["U4_substitute_T_or_flag_mismatches"] and not C["U4_checkpoint_mismatches"]
                     and not C["U4_substitute_flagged_bests"] and not C["U4_policy_or_attack_violations"]
                     and not C["U5_random_tasks_differing_from_g4"] and not C["U5_greedy_tasks_differing_from_g4"]
                     and C["U6_fresh_max_abs_diff"] <= tol and not C["U7_mismatches"] and C["U7_max_score_diff"] <= tol
                     and not C["U7_d8_flag_disagreements"] and not C["U8_band_mismatches"] and not C["U9_mismatches"]
                     and (base_ok is None or base_ok))
    (run / "audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
