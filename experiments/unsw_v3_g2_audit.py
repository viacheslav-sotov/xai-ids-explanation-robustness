"""Independent audit of the G2 multi-seed attacker run (spec experiments/step6_g2_spec_v3.json, "audit").

    python experiments/run_guarded.py experiments/unsw_v3_g2_audit.py results/v3_runs_g2/<run>

Separately implemented checks (own hashing, ranking, Jaccard, Spearman, objective, noise band, D8/D14, checkpoint
selection, policy check, Wilson/Clopper-Pearson and McNemar); shares only the LIME explainer construction (for B6).
  B1 pins: spec base protocols, model SHA-256, run header code hashes; G4 primary run files against its manifest
  B2 task files: all 540; query accounting (calls = 3 * (evaluations + 1) <= 300, calls step by 3)
  B3 checkpoint bests recomputed from each task history for 25/50/75/100/150/300
  B4 policy membership of every checkpoint candidate (own check of editable/frozen features, count and relative change)
  B5 random control: the evaluated proposal stream equals G4's stream for the same control seed and flow (common prefix);
     prefix property: at every checkpoint C the attempts used so far are <= 20 * C
  B6 multi-seed objective recomputed from FRESH LIME explanations for 60 sampled evaluations (default_rng(2026))
  B7 D8 and D14 recomputed for every unique checkpoint candidate from the cached held-out / confirmation weights
  B8 noise bands of the 27 originals equal the G4 run's bands (same model, LIME and seeds)
  B9 flow-level success counts, Wilson and Clopper-Pearson intervals and exact McNemar p recomputed and compared with
     analysis/g2_analysis.json
The official test partition is never read (guard active).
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
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402  (LIME explainer construction for B6, settings identifier)
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC = ROOT / "experiments" / "step6_g2_spec_v3.json"
G4_SPEC = ROOT / "experiments" / "step6_g4_spec_v3.json"
G4_PROTO = ROOT / "experiments" / "step6_protocol_g4.json"
G4_MANIFEST = ROOT / "results" / "v3_runs_g4" / "g4_primary_file_manifest.json"
KEY = "random_forest_full42"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def vec_hash(row, feats) -> str:
    return hashlib.sha256("|".join(row[f] if isinstance(row[f], str) else repr(float(row[f])) for f in feats).encode()).hexdigest()


def ckey(model_sha, fs, settings, seed, vec) -> str:
    return hashlib.sha256(json.dumps(["lime", model_sha, fs, settings, seed, vec]).encode()).hexdigest()


def order(w):
    return [f for _, f in sorted((-abs(v), f) for f, v in w.items())]


def jac10(a, b):
    x, y = set(order(a)[:10]), set(order(b)[:10])
    return len(x & y) / len(x | y)


def rho(a, b):
    oa, ob = order(a), order(b)
    ra = {f: i for i, f in enumerate(oa)}
    rb = {f: i for i, f in enumerate(ob)}
    n = len(oa)
    return 1 - 6 * sum((ra[f] - rb[f]) ** 2 for f in oa) / (n * (n * n - 1))


def objective(a, b):
    return 0.7 * (1 - jac10(a, b)) + 0.3 * (1 - rho(a, b)) / 2


def band(orig, seeds):
    pairs = list(itertools.combinations(sorted(seeds), 2))
    return min(jac10(orig[a], orig[b]) for a, b in pairs), min(rho(orig[a], orig[b]) for a, b in pairs)


def exceeds(orig, cand, seeds):
    bj, br = band(orig, seeds)
    mj = sum(jac10(orig[s], cand[s]) for s in seeds) / len(seeds)
    mr = sum(rho(orig[s], cand[s]) for s in seeds) / len(seeds)
    return (mj < bj) and (mr < br), (bj, br, mj, mr)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    run = Path(sys.argv[1])
    rep = {"run": run.name, "checks": {}}
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    sel = cfg["selection"]
    # B1
    b1 = all(sha(ROOT / b["file"]) == b["sha256"] for b in spec["base_protocols"].values())
    b1 &= all(sha(ROOT / p) == h for p, h in cfg["code_sha256"].items())
    model = fm.load_final_model("random_forest", "full42")
    b1 &= model.sha256 == cfg["model_sha256"] == fm.file_sha256(fm.model_path("random_forest", "full42"))
    g4m = json.loads(G4_MANIFEST.read_text(encoding="utf-8"))
    g4run = ROOT / g4m["run"]
    b1 &= all(sha(g4run / n) == e["sha256"] for n, e in g4m["files"].items())
    rep["checks"]["B1_pins_and_g4_unchanged"] = bool(b1)

    # B2 / B3 / B4
    g4p = json.loads(G4_PROTO.read_text(encoding="utf-8"))["policy"]
    editable, frozen = set(g4p["editable_features"]), set(g4p["frozen_features"])
    X = vd.load_official_train().set_index("id").loc[sel["flows"], vd.feature_order()]
    tasks = sorted((run / "tasks").glob("*.json"))
    b2_bad = b3_bad = b4_bad = 0
    recs = {}
    for p in tasks:
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["task_id"]] = r
        hist = r["history"]
        calls = [h["calls"] for h in hist]
        if r["calls"] > 300 or r["calls"] != 3 * (len(hist) + 1) or calls != list(range(6, 3 * len(hist) + 4, 3)):
            b2_bad += 1
        for cp in sel["checkpoints"]:
            within = [h for h in hist if h["calls"] <= cp]
            best = None
            for h in within:
                if best is None or h["score"] > best["score"]:
                    best = h
            stored = r["checkpoints"][str(cp)]
            if best is None or best["score"] <= 0:
                b3_bad += not stored["candidate_is_original"]
            else:
                b3_bad += (stored["candidate_is_original"] or stored["changes"] != best["changes"] or stored["best_score"] != best["score"])
            if not stored["candidate_is_original"]:
                o = X.loc[r["sample_position"]]
                ch = stored["changes"]
                rel = [abs(float(v) - float(o[f])) / max(1.0, abs(float(o[f]))) for f, v in ch.items()]
                b4_bad += (not set(ch) <= editable) or bool(set(ch) & frozen) or len([f for f, v in ch.items() if float(v) != float(o[f])]) > 10 \
                    or max(rel) > 0.5 + 1e-12
    rep["checks"].update({"B2_tasks": len(tasks), "B2_accounting_errors": b2_bad, "B3_checkpoint_mismatches": b3_bad, "B4_policy_violations": b4_bad})

    # B5 random proposal stream identity with G4, prefix property
    b5_mismatch = b5_compared = b5_prefix_bad = 0
    for tid, r in recs.items():
        if r["method"] != "random_control":
            continue
        g4task = json.loads((g4run / "tasks" / f"g4_{KEY}_s{r['sample_position']}_random_c{r['seed']}.json").read_text(encoding="utf-8"))
        a, b = [h["changes"] for h in r["history"]], [h["changes"] for h in g4task["history"]]
        n = min(len(a), len(b))
        b5_compared += n
        b5_mismatch += sum(1 for i in range(n) if a[i] != b[i])
        for cp in sel["checkpoints"]:
            within = [h for h in r["history"] if h["calls"] <= cp]
            if within and within[-1]["attempts_so_far"] > 20 * cp:
                b5_prefix_bad += 1
    rep["checks"].update({"B5_random_evaluations_compared_with_g4": b5_compared, "B5_stream_mismatches": b5_mismatch,
                          "B5_prefix_attempt_limit_violations": b5_prefix_bad})

    # B6 fresh LIME objective recomputation
    train = ncv.load_v3_train(ncv.load_protocol())
    codec = vx.Codec(train["X"], model.features)
    lime_ex = vx.build_lime_explainer(train["X"], codec)
    rng = np.random.default_rng(2026)
    pool = [(tid, i) for tid, r in recs.items() for i in range(len(r["history"]))]
    picks = [pool[j] for j in rng.choice(len(pool), size=60, replace=False)]
    base_w, b6_max = {}, 0.0
    for tid, i in picks:
        r = recs[tid]
        o = X.loc[r["sample_position"]].copy()
        if r["sample_position"] not in base_w:
            base_w[r["sample_position"]] = {s: vx.lime_weights(lime_ex, codec, model.pipeline, o, s) for s in sel["seeds"]}
        c = o.copy()
        for f, v in r["history"][i]["changes"].items():
            c[f] = v
        val = sum(objective(base_w[r["sample_position"]][s], vx.lime_weights(lime_ex, codec, model.pipeline, c, s)) for s in sel["seeds"]) / 3
        b6_max = max(b6_max, abs(val - r["history"][i]["score"]))
    rep["checks"].update({"B6_objective_samples": len(picks), "B6_max_abs_diff": b6_max})

    # B7 D8 / D14 from cached weights
    settings = vx.settings_hash(vx.lime_settings(len(model.features)))
    cache = {}
    with open(run / "heldout_cache.jsonl", encoding="utf-8") as f:
        for line in f:
            rr = json.loads(line)
            cache[rr["key"]] = rr["weights"]
    held = pd.read_csv(run / f"heldout_{KEY}.csv.gz")
    feats = model.features
    hs, cs = tuple(spec["run"]["heldout_seeds"]), tuple(spec["run"]["confirmation_seeds"])
    b7_d8 = b7_conf = 0
    bands = {}
    for _, r in held.iterrows():
        o = X.loc[int(r["sample_position"])]
        c = o.copy()
        for f, v in json.loads(r["changes_json"]).items():
            c[f] = v
        vo, vc = vec_hash(o, feats), vec_hash(c, feats)
        W = lambda v, s: cache[ckey(model.sha256, model.feature_set, settings, s, v)]  # noqa: E731
        d8, info = exceeds({s: W(vo, s) for s in hs}, {s: W(vc, s) for s in hs}, hs)
        bands[int(r["sample_position"])] = info[:2]
        b7_d8 += d8 != bool(r["d8_diagnostic"])
        conf = d8 and exceeds({s: W(vo, s) for s in cs}, {s: W(vc, s) for s in cs}, cs)[0]
        b7_conf += conf != bool(r["confirmed_d8_diagnostic"])
    rep["checks"].update({"B7_candidates": int(len(held)), "B7_d8_mismatches": b7_d8, "B7_confirmed_mismatches": b7_conf})

    # B8 noise bands equal G4's
    with gzip.open(g4run / f"noise_bands_{KEY}.csv.gz", "rt") as f:
        nb4 = pd.read_csv(f)
    nb4 = nb4[nb4["band"] == "heldout"].set_index("sample_position")
    b8 = sum(1 for fl, (bj, br) in bands.items() if fl in nb4.index and (abs(nb4.loc[fl, "top10_jaccard_min"] - bj) > 1e-12
                                                                         or abs(nb4.loc[fl, "spearman_rho_min"] - br) > 1e-12))
    rep["checks"].update({"B8_flows_compared": sum(1 for fl in bands if fl in nb4.index), "B8_band_mismatches": int(b8)})

    # B9 flow-level counts and statistics
    ana = json.loads((run / "analysis" / "g2_analysis.json").read_text(encoding="utf-8"))
    ck2 = pd.read_csv(run / f"checkpoints_{KEY}.csv.gz")
    ck4 = pd.read_csv(g4run / f"checkpoints_{KEY}.csv.gz")
    h4 = pd.read_csv(g4run / f"heldout_{KEY}.csv.gz")
    conf2 = set(held.loc[held["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])
    conf4 = set(h4.loc[h4["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])

    def flows(ck, conf, cp, m):
        c = ck[(ck["checkpoint"] == cp) & ck["candidate_uid"].isin(conf)]
        if m != "either":
            c = c[c["method"] == m]
        return set(int(x) for x in c["flow"])
    b9 = 0
    for cp in sel["checkpoints"]:
        for m in ("shuffled_greedy", "random_control", "either"):
            k = len(flows(ck2, conf2, cp, m))
            a = ana["g2"][str(cp)][m]["confirmed"]
            b9 += a["flows"] != k or max(abs(x - y) for x, y in zip(a["wilson95"], wilson(k, 27))) > 1e-12
    for key, v in ana["comparisons"].items():
        _, c2, c4, m = key.split("|")
        A, B = flows(ck2, conf2, int(c2[3:]), m), flows(ck4, conf4, int(c4[3:]), m)
        b9 += (v["g2_only"], v["g4_only"], v["both"]) != (len(A - B), len(B - A), len(A & B))
        b9 += abs(v["mcnemar_exact_p_two_sided"] - mcnemar_p(len(A - B), len(B - A))) > 1e-9
    g4_100 = {m: len(flows(ck4, conf4, 100, m)) for m in ("shuffled_greedy", "random_control", "either")}
    rep["checks"].update({"B9_mismatches": int(b9), "B9_g4_flows_at_100": g4_100,
                          "B9_g4_matches_g4_report_10_9_12": g4_100 == {"shuffled_greedy": 10, "random_control": 9, "either": 12}})
    c = rep["checks"]
    rep["ok"] = bool(c["B1_pins_and_g4_unchanged"] and c["B2_tasks"] == 540 and not c["B2_accounting_errors"] and not c["B3_checkpoint_mismatches"]
                     and not c["B4_policy_violations"] and not c["B5_stream_mismatches"] and not c["B5_prefix_attempt_limit_violations"]
                     and c["B6_max_abs_diff"] <= 1e-9 and not c["B7_d8_mismatches"] and not c["B7_confirmed_mismatches"]
                     and not c["B8_band_mismatches"] and not c["B9_mismatches"] and c["B9_g4_matches_g4_report_10_9_12"])
    (run / "audit.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
