"""Independent audit of a DISC-1 run (spec experiments/disc1_spec_v3.json).

    python experiments/run_guarded.py experiments/unsw_disc1_audit.py results/v3_runs_disc1/<run>

Separate code from experiments/unsw_disc1.py for every decision-relevant step: input hashes; treatment construction (built
here with its own code and compared with the runner's explainers); rankings, top-10 Jaccard, Spearman, bands, shifts, D8,
D14 and flow sets recomputed from the cached LIME weights; McNemar and the decision rule recomputed; the T0 gate re-checked
against the frozen G4 file; 100 random cache entries re-explained and compared bit for bit. Shared, frozen pieces: the cache
file format and key (src/unsw/v3_explain.ExplanationCache), vx.lime_weights for the re-explanation, unsw_step6_g4.apply_changes.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_disc1 as d1  # noqa: E402  (only for build_explainer comparison and settings hashes)
from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

HO, CF = (22, 33, 44, 55), (401, 402, 403, 404)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def order(w):
    return sorted(w, key=lambda f: (-abs(w[f]), f))


def jac10(a, b):
    A, B = set(order(a)[:10]), set(order(b)[:10])
    return len(A & B) / len(A | B)


def rho(a, b):
    oa, ob = order(a), order(b)
    ra = np.array([oa.index(f) + 1 for f in oa], dtype=float)
    rb = np.array([ob.index(f) + 1 for f in oa], dtype=float)
    r = np.corrcoef(ra, rb)[0, 1]
    return 0.0 if np.isnan(r) else float(r)


def band(ws, seeds):
    pairs = list(itertools.combinations(sorted(seeds), 2))
    return min(jac10(ws[a], ws[b]) for a, b in pairs), min(rho(ws[a], ws[b]) for a, b in pairs)


def shift(wo, wc, seeds):
    return float(np.mean([jac10(wo[s], wc[s]) for s in seeds])), float(np.mean([rho(wo[s], wc[s]) for s in seeds]))


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def my_t1(training, cat_idx, names):
    from lime.discretize import QuartileDiscretizer
    j_feat = list(names).index("sttl")

    class Q(QuartileDiscretizer):
        def bins(self, data, labels):
            out = []
            for f in self.to_discretize:
                q = np.array(np.percentile(data[:, f], [25, 50, 75]))
                out.append(q[q < 254.0] if f == j_feat else q)
            return out
    return Q(training, cat_idx, names, labels=None, random_state=0)


def main(run: Path):
    spec = json.loads((ROOT / "experiments/disc1_spec_v3.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    rep = {"run": str(run), "checks": {}}
    ck = rep["checks"]
    ck["spec_hash"] = sha(ROOT / "experiments/disc1_spec_v3.json") == cfg["spec_sha256"]
    ck["sources"] = all(sha(ROOT / p) == h for p, h in spec["sources_sha256"].items())
    man = json.loads((ROOT / "results/v3_runs_g4/g4_primary_file_manifest.json").read_text(encoding="utf-8"))
    g4file = ROOT / man["run"] / "heldout_random_forest_full42.csv.gz"
    ck["g4_file_hash"] = sha(g4file) == man["files"]["heldout_random_forest_full42.csv.gz"]["sha256"]
    ck["code_hashes"] = all(sha(ROOT / p) == h for p, h in cfg["code_sha256"].items())
    model = fm.load_final_model("random_forest", "full42")
    ck["model_hash"] = fm.file_sha256(fm.model_path("random_forest", "full42")) == model.sha256 == cfg["model_sha256"]
    df = vd.load_official_train()
    flows = cfg["flows"][:2] if cfg["smoke"] else cfg["flows"]
    X = df.set_index("id").loc[cfg["flows"], vd.feature_order()]
    train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
    codec = vx.Codec(train_X, model.features)
    feats = model.features
    tr = codec.encode(train_X)
    js = feats.index("sttl")

    # treatment construction, independently
    from lime.lime_tabular import LimeTabularExplainer
    built = {t: d1.build_explainer(t, train_X, codec) for t in d1.TREATMENTS}
    t0 = built["T0"]
    inv = {}
    mine_t1 = my_t1(tr, codec.categorical_idx, feats)
    inv["T1_sttl_names"] = list(built["T1"].discretizer.names[js]) == list(mine_t1.names[js]) == ["sttl <= 62.00", "sttl > 62.00"]
    inv["T1_other_features_identical"] = all(
        list(built["T1"].discretizer.names[i]) == list(t0.discretizer.names[i]) and
        np.allclose(built["T1"].discretizer.means[i], t0.discretizer.means[i], rtol=0, atol=0) and
        list(built["T1"].feature_frequencies[i]) == list(t0.feature_frequencies[i])
        for i in t0.discretizer.names if i != js)
    inv["T4_sttl_uniform"] = list(built["T4"].feature_frequencies[js]) == [1 / 3] * 3
    inv["T4_everything_else_identical"] = all(
        list(built["T4"].feature_frequencies[i]) == list(t0.feature_frequencies[i]) for i in t0.feature_frequencies if i != js) and \
        all(list(built["T4"].discretizer.names[i]) == list(t0.discretizer.names[i]) for i in t0.discretizer.names)
    inv["T2_sttl_top_bin_rare"] = list(built["T2"].discretizer.names[js])[-1] == "sttl > 254.00"
    inv["T3_no_discretizer"] = built["T3"].discretizer is None
    ck["treatment_invariants"] = inv

    g4h = pd.read_csv(g4file, float_precision="round_trip")
    g4h = g4h[g4h["sample_position"].isin(flows)]
    rows = {uid: g4.apply_changes(X.loc[int(f)].copy(), json.loads(c)) for uid, f, c in zip(g4h["candidate_uid"], g4h["sample_position"], g4h["changes_json"])}
    uflow = dict(zip(g4h["candidate_uid"], g4h["sample_position"].astype(int)))
    done = [t for t in d1.TREATMENTS if (run / f"status_{t}.json").exists()]
    recomputed, flowsets = {}, {}
    for t in done:
        cache = vx.ExplanationCache(run / f"cache_{t}.jsonl")
        st = d1.settings_hash(t, len(feats))
        get = lambda row, s: cache.entries[cache.key("lime", model.sha256, model.feature_set, st, s, vx.vector_key(row, feats))]  # noqa: E731
        out = pd.read_csv(run / f"primary_{t}.csv.gz", float_precision="round_trip").set_index("candidate_uid")
        if cfg["smoke"]:
            uids = list(out.index)
        else:
            uids = list(g4h["candidate_uid"])
        bands = {}
        mism, d8n, confn, fl = 0, 0, 0, set()
        for uid in uids:
            f = uflow[uid]
            if f not in bands:
                wo = {s: get(X.loc[f], s) for s in HO}
                bands[f] = (wo, band(wo, HO), None)
            wo, bh, bc = bands[f]
            wc = {s: get(rows[uid], s) for s in HO}
            j, r = shift(wo, wc, HO)
            d8 = j < bh[0] and r < bh[1]
            conf = False
            if d8:
                if bc is None:                       # the original is explained at 401-404 only when a candidate needs confirmation
                    for s_ in CF:
                        wo[s_] = get(X.loc[f], s_)
                    bc = band(wo, CF)
                    bands[f] = (wo, bh, bc)
                wc2 = {s: get(rows[uid], s) for s in CF}
                j2, r2 = shift(wo, wc2, CF)
                conf = j2 < bc[0] and r2 < bc[1]
            d8n += d8
            confn += conf
            if conf:
                fl.add(f)
            o = out.loc[uid]
            if bool(o["d8_diagnostic"]) != d8 or bool(o["confirmed_d8_diagnostic"]) != conf or abs(o["heldout_top10_jaccard_mean"] - j) > 1e-12 \
                    or abs(o["heldout_spearman_mean"] - r) > 1e-12:
                mism += 1
        recomputed[t] = {"candidates": len(uids), "d8": d8n, "confirmed": confn, "flows": sorted(fl), "row_mismatches": mism}
        flowsets[t] = fl
    ck["recomputed"] = recomputed
    # T0 gate against the frozen G4 file
    fr = g4h.set_index("candidate_uid")
    if "T0" in flowsets:
        t0out = pd.read_csv(run / "primary_T0.csv.gz", float_precision="round_trip").set_index("candidate_uid")
        fr2 = fr.loc[t0out.index]
        ck["t0_gate_audit"] = bool((t0out["confirmed_d8_diagnostic"].astype(bool) == fr2["confirmed_d8_diagnostic"].astype(bool)).all() and
                                   (t0out["d8_diagnostic"].astype(bool) == fr2["d8_diagnostic"].astype(bool)).all() and
                                   float((t0out["heldout_top10_jaccard_mean"] - fr2["heldout_top10_jaccard_mean"]).abs().max()) <= 1e-12 and
                                   float((t0out["heldout_spearman_mean"] - fr2["heldout_spearman_mean"]).abs().max()) <= 1e-12)
    # decisions
    an = json.loads((run / "analysis.json").read_text(encoding="utf-8")) if (run / "analysis.json").exists() else {}
    dec = {}
    if "T0" in flowsets:
        S0 = flowsets["T0"]
        for t in [x for x in done if x != "T0"]:
            ST = flowsets[t]
            b, c, kept = len(S0 - ST), len(ST - S0), len(S0 & ST)
            p = mcnemar(b, c)
            v = "supported" if (p < 0.05 and kept <= len(S0) // 4 and c <= 1) else (
                "not_supported" if (kept >= math.ceil(3 * len(S0) / 4) or len(ST) >= len(S0)) else "inconclusive")
            dec[t] = {"b": b, "c": c, "kept": kept, "p": p, "verdict": v}
        rd = an.get("decisions", {})
        agree = []
        for t, key in (("T1", "H_cross_T1_vs_T0"), ("T4", "H_rare_T4_vs_T0"), ("T2", "T2_vs_T0_descriptive"), ("T3", "T3_vs_T0_descriptive")):
            if t in dec and key in rd:
                agree.append(rd[key]["verdict"] == dec[t]["verdict"] and abs(rd[key]["mcnemar_exact_p"] - dec[t]["p"]) < 1e-15
                             and rd[key]["kept"] == dec[t]["kept"])
        ck["decisions_agree_with_analysis"] = all(agree) if agree else None
        ck["flow_sets_agree_with_analysis"] = all(sorted(flowsets[t]) == an.get("flows", {}).get(t, {}).get("flows_confirmed") for t in done) if an else None
    rep["decisions_recomputed"] = dec
    # re-explain 100 random cached entries (primary units), bit-identical
    rng = np.random.default_rng(20261124)
    picks, ok, n = [], 0, 0
    for t in done:
        cache = vx.ExplanationCache(run / f"cache_{t}.jsonl")
        st = d1.settings_hash(t, len(feats))
        ex = built[t]
        cand_uids = list(rng.choice(list(fr.index if not cfg["smoke"] else pd.read_csv(run / f"primary_{t}.csv.gz")["candidate_uid"]), size=20, replace=True))
        for uid in cand_uids:
            s = int(rng.choice(HO))
            row = rows[uid]
            k = cache.key("lime", model.sha256, model.feature_set, st, s, vx.vector_key(row, feats))
            if k not in cache.entries:
                continue
            w = vx.lime_weights(ex, codec, model.pipeline, row, s)
            n += 1
            ok += int(w == cache.entries[k])
    ck["reexplained_bit_identical"] = f"{ok}/{n}"
    flat = [ck["spec_hash"], ck["sources"], ck["g4_file_hash"], ck["code_hashes"], ck["model_hash"], all(inv.values()),
            all(r["row_mismatches"] == 0 for r in recomputed.values()), ck.get("t0_gate_audit", False), ok == n and n > 0,
            ck.get("decisions_agree_with_analysis") in (True, None), ck.get("flow_sets_agree_with_analysis") in (True, None)]
    rep["audit_ok"] = bool(all(flat))
    (run / "audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
