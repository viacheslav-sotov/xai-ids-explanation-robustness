"""Independent audit of DEF-1 (spec experiments/def1_spec_v3.json, "audit").

    python experiments/run_guarded.py experiments/unsw_def1_audit.py results/v3_runs_def1/<run>

Own implementations of: vector hash, cache key, row reconstruction, averaging, ranking, top-10 Jaccard, Spearman,
band (6 pairs), shift (4 groups), strict defended D8/D14, display metrics, fidelity, flow-level success, Wilson and
exact McNemar. Shares with the runner only the LIME explainer construction (C4) and the settings identifier.
  C1 input hashes: spec measurement sources, ALL files of the G4 primary and G2 runs against their manifests, model,
     run-header code hashes
  C2 candidate vectors rebuilt independently from the frozen G4/G2 files; set and uid mapping equal vectors.json
  C3 every candidate's band, shift, defended D8/D14/success and display metrics recomputed from cached weights
  C4 10 sampled averaged explanations recomputed from FRESH LIME calls (default_rng(2026))
  C5 fidelity (E_D vs seeds 11-55 on the originals) recomputed
  C6 flow-level counts, Wilson intervals and McNemar p recomputed and compared with analysis/def1_analysis.json
  C7 seed groups disjoint from each other and from all seeds used elsewhere
The official test partition is never read (guard active).
"""
from __future__ import annotations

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
from src.unsw import v3_explain as vx  # noqa: E402  (LIME construction for C4; settings identifier)
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC = ROOT / "experiments" / "def1_spec_v3.json"
KEY = "random_forest_full42"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def vhash(row, feats):
    return hashlib.sha256("|".join(row[f] if isinstance(row[f], str) else repr(float(row[f])) for f in feats).encode()).hexdigest()


def ckey(msha, fs, st, seed, vec):
    return hashlib.sha256(json.dumps(["lime", msha, fs, st, seed, vec]).encode()).hexdigest()


def order(w):
    return [f for _, f in sorted((-abs(v), f) for f, v in w.items())]


def jac(a, b):
    x, y = set(order(a)[:10]), set(order(b)[:10])
    return len(x & y) / len(x | y)


def rho(a, b):
    oa, ob = order(a), order(b)
    ra, rb = {f: i for i, f in enumerate(oa)}, {f: i for i, f in enumerate(ob)}
    n = len(oa)
    return 1 - 6 * sum((ra[f] - rb[f]) ** 2 for f in oa) / (n * (n * n - 1))


def avg(ws):
    return {f: sum(w[f] for w in ws) / len(ws) for f in ws[0]}


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main() -> None:
    run = Path(sys.argv[1])
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    rep = {"run": run.name, "checks": {}}
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    # C1
    ok = all(sha(ROOT / p) == h for p, h in spec["measurement_rule"]["source_sha256"].items())
    ok &= all(sha(ROOT / p) == h for p, h in cfg["code_sha256"].items()) and cfg["spec_sha256"] == sha(SPEC)
    nfiles = 0
    for c in spec["inputs"]["candidate_sets"].values():
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        for n_, e in man["files"].items():
            nfiles += 1
            ok &= sha(ROOT / man["run"] / n_) == e["sha256"]
    model = fm.load_final_model("random_forest", "full42")
    ok &= model.sha256 == cfg["model_sha256"] == fm.file_sha256(fm.model_path("random_forest", "full42"))
    rep["checks"].update({"C1_hashes_ok": bool(ok), "C1_g2_g4_files_checked": nfiles})
    # C7
    m = spec["measurement_rule"]
    G = {"D": [301, 302, 303, 304, 305], **m["band_groups"], **m["confirmation_groups"]}
    alls = [s for g in G.values() for s in g]
    used = {s for g in spec["seed_independence"]["used_elsewhere"].values() for s in g}
    rep["checks"]["C7_seeds_disjoint"] = bool(len(alls) == len(set(alls)) == 45 and not set(alls) & used)
    # C2
    feats_all = vd.feature_order()
    from experiments import unsw_v3_g4 as g4v3  # flow list only
    flows = sorted(int(x) for x in g4v3.load_spec()["subsample"]["official_ids"])
    X = vd.load_official_train().set_index("id").loc[flows, feats_all]
    mine = {}
    for f in flows:
        mine[vhash(X.loc[f], feats_all)] = {"flow": f, "kind": "original", "changes": {}, "uids": set()}
    for name, c in spec["inputs"]["candidate_sets"].items():
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        for _, r in pd.read_csv(ROOT / man["run"] / c["file"]).iterrows():
            f = int(r["sample_position"])
            row = X.loc[f].copy()
            ch = json.loads(r["changes_json"])
            for k, v in ch.items():
                row[k] = v
            mine.setdefault(vhash(row, feats_all), {"flow": f, "kind": "candidate", "changes": ch, "uids": set()})["uids"].add(f"{name}|{r['candidate_uid']}")
    vec = json.loads((run / "vectors.json").read_text(encoding="utf-8"))
    theirs = {}
    for v in vec:
        row = X.loc[v["flow"]].copy()
        for k, val in v["changes"].items():
            row[k] = val
        theirs[vhash(row, feats_all)] = set(v["uids"])
    rep["checks"]["C2_vectors"] = len(vec)
    rep["checks"]["C2_identical"] = bool(set(mine) == set(theirs) and all(mine[k]["uids"] == theirs[k] for k in mine))
    # cache
    cache = {}
    for p in sorted(run.glob("cache_*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["key"] in cache and cache[r["key"]] != r["weights"]:
                    rep["checks"]["C3_cache_conflict"] = True
                cache[r["key"]] = r["weights"]
    st = vx.settings_hash(vx.lime_settings(len(model.features)))
    feats = model.features

    def E(row, ss):
        vh = vhash(row, feats)
        return avg([cache[ckey(model.sha256, model.feature_set, st, s, vh)] for s in ss])
    B, C = ["B1", "B2", "B3", "B4"], ["C1", "C2", "C3", "C4"]
    orig = {}
    for f in flows:
        e = {g: E(X.loc[f], G[g]) for g in ["D"] + B + C}
        pb, pc = list(itertools.combinations(B, 2)), list(itertools.combinations(C, 2))
        orig[f] = {"E": e, "bj": min(jac(e[a], e[b]) for a, b in pb), "br": min(rho(e[a], e[b]) for a, b in pb),
                   "cj": min(jac(e[a], e[b]) for a, b in pc), "cr": min(rho(e[a], e[b]) for a, b in pc)}
    cand = pd.read_csv(run / "def1_candidates.csv.gz")
    bad, mx = 0, 0.0
    by_vid = {v["vec_id"]: v for v in vec}
    for _, r in cand.iterrows():
        v = by_vid[int(r["vec_id"])]
        o = orig[v["flow"]]
        row = X.loc[v["flow"]].copy()
        for k, val in v["changes"].items():
            row[k] = val
        e = {g: E(row, G[g]) for g in ["D"] + B}
        sj = sum(jac(o["E"][g], e[g]) for g in B) / 4
        sr = sum(rho(o["E"][g], e[g]) for g in B) / 4
        d8 = sj < o["bj"] and sr < o["br"]
        d14 = False
        if d8:
            ec = {g: E(row, G[g]) for g in C}
            cj = sum(jac(o["E"][g], ec[g]) for g in C) / 4
            cr = sum(rho(o["E"][g], ec[g]) for g in C) / 4
            d14 = cj < o["cj"] and cr < o["cr"]
        dj, dr = jac(o["E"]["D"], e["D"]), rho(o["E"]["D"], e["D"])
        t1 = float(order(o["E"]["D"])[0] != order(e["D"])[0])
        for a_, b_ in ((sj, r["shiftB_top10_jaccard_mean"]), (sr, r["shiftB_spearman_rho_mean"]), (o["bj"], r["bandB_top10_jaccard_min"]),
                       (o["br"], r["bandB_spearman_rho_min"]), (dj, r["display_top10_jaccard"]), (dr, r["display_spearman_rho"]), (t1, r["display_top1_changed"])):
            mx = max(mx, abs(a_ - b_))
        bad += (d8 != bool(r["defended_d8"])) + (d14 != bool(r["defended_d14"])) + ((d8 and d14) != bool(r["defended_success"]))
    rep["checks"].update({"C3_candidates": int(len(cand)), "C3_flag_mismatches": int(bad), "C3_max_abs_diff": mx})
    # C4 fresh LIME
    train = ncv.load_v3_train(ncv.load_protocol())
    codec = vx.Codec(train["X"], model.features)
    lime_ex = vx.build_lime_explainer(train["X"], codec)
    rng = np.random.default_rng(2026)
    c4 = 0.0
    for j in rng.choice(len(cand), size=10, replace=False):
        v = by_vid[int(cand.iloc[int(j)]["vec_id"])]
        row = X.loc[v["flow"]].copy()
        for k, val in v["changes"].items():
            row[k] = val
        g = ["D", "B1", "B2", "B3", "B4"][int(j) % 5]
        fresh = avg([vx.lime_weights(lime_ex, codec, model.pipeline, row, s) for s in G[g]])
        cached = E(row, G[g])
        c4 = max(c4, max(abs(fresh[f] - cached[f]) for f in feats))
    rep["checks"]["C4_fresh_max_abs_diff"] = c4
    # C5 fidelity
    fid = pd.read_csv(run / "def1_fidelity.csv.gz")
    c5 = 0.0
    for _, r in fid.iterrows():
        f, s = int(r["flow"]), int(r["seed"])
        w = cache[ckey(model.sha256, model.feature_set, st, s, vhash(X.loc[f], feats))]
        c5 = max(c5, abs(jac(orig[f]["E"]["D"], w) - r["top10_jaccard"]), abs(rho(orig[f]["E"]["D"], w) - r["spearman_rho"]))
    rep["checks"].update({"C5_fidelity_rows": int(len(fid)), "C5_max_abs_diff": c5})
    # C6 flow-level
    ana = json.loads((run / "analysis" / "def1_analysis.json").read_text(encoding="utf-8"))
    succ = {}
    for _, r in cand.iterrows():
        for u in r["uids"].split(";"):
            succ[u] = bool(r["defended_success"])
    c6 = 0
    for key, v in ana["cells"].items():
        name_cp, method = key.split("|")
        name, cp = name_cp.split("@")
        c = spec["inputs"]["candidate_sets"][name]
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        h = pd.read_csv(ROOT / man["run"] / c["file"])
        ck = pd.read_csv(ROOT / man["run"] / f"checkpoints_{KEY}.csv.gz")
        ck = ck[ck["checkpoint"] == int(cp)]
        if method != "either":
            ck = ck[ck["method"] == method]
        conf = set(h.loc[h["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])
        U = set(int(x) for x in ck.loc[ck["candidate_uid"].isin(conf), "flow"])
        D = set(int(x) for x in ck.loc[ck["candidate_uid"].map(lambda u: succ.get(f"{name}|{u}", False)), "flow"])
        c6 += (v["undefended"]["flows"], v["defended"]["flows"], v["both"], v["undefended_only"], v["defended_only"]) != (len(U), len(D), len(U & D), len(U - D), len(D - U))
        c6 += max(abs(x - y) for x, y in zip(v["defended"]["wilson95"], wilson(len(D), 27))) > 1e-12
        c6 += abs(v["mcnemar_exact_p_two_sided"] - mcn(len(U - D), len(D - U))) > 1e-9
    rep["checks"]["C6_mismatches"] = int(c6)
    c = rep["checks"]
    rep["ok"] = bool(c["C1_hashes_ok"] and c["C7_seeds_disjoint"] and c["C2_identical"] and not c.get("C3_cache_conflict")
                     and c["C3_flag_mismatches"] == 0 and c["C3_max_abs_diff"] <= 1e-12 and c["C4_fresh_max_abs_diff"] <= 1e-12
                     and c["C5_max_abs_diff"] <= 1e-12 and c["C6_mismatches"] == 0)
    (run / "audit.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
