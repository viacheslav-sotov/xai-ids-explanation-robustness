"""DISC-1: explainer-intervention test of the rare-LIME-bin hypothesis for the G4 Random Forest successes
(spec experiments/disc1_spec_v3.json).

    python experiments/run_guarded.py experiments/unsw_disc1.py --init                 (new run folder, inputs hash-checked)
    python experiments/run_guarded.py experiments/unsw_disc1.py --treatment T0 --run <run>   (one process per treatment)
    python experiments/run_guarded.py experiments/unsw_disc1.py --analyze --run <run>
    python experiments/run_guarded.py experiments/unsw_disc1.py --smoke                (2 flows x 3 candidates, T0 and T1)

Only the LIME explainer's discretization changes between treatments; the model, its predictions, the frozen G4 candidate
vectors, the seeds and D8/D14 (experiments.unsw_targeted_heldout.evaluate_candidates) are unchanged. Candidates are
UNCONSTRAINED DIAGNOSTIC vectors and never physically realizable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_targeted_heldout as ho  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "disc1_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_disc1"
KEY = "random_forest_full42"
TREATMENTS = ("T0", "T1", "T2", "T3", "T4")
TOUCHED_CODE = ["experiments/unsw_disc1.py", "experiments/disc1_spec_v3.json", "experiments/unsw_targeted_heldout.py",
                "experiments/unsw_step6_g4.py", "src/unsw/v3_explain.py"]
STTL, STTL_CUT = "sttl", 254.0
HELDOUT, PART_B, CONFIRM, SEARCH = (22, 33, 44, 55), (11, 22, 33, 44, 55), (401, 402, 403, 404), 11
GATE_TOL = 1e-12


class DISC1Error(RuntimeError):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def check_inputs(spec) -> dict[str, str]:
    out = {}
    for p, h in spec["sources_sha256"].items():
        if sha(ROOT / p) != h:
            raise DISC1Error(f"{p} changed since DISC-1 was frozen")
    man = json.loads((ROOT / "results/v3_runs_g4/g4_primary_file_manifest.json").read_text(encoding="utf-8"))
    run = ROOT / man["run"]
    for f in (f"heldout_{KEY}.csv.gz",):
        got = sha(run / f)
        if got != man["files"][f]["sha256"]:
            raise DISC1Error(f"G4 {f} differs from its manifest")
        out[f] = got
    out["g4_run"] = man["run"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Treatments (explainer only)
# ---------------------------------------------------------------------------------------------------------------------
def _kwargs(train_X: pd.DataFrame, codec: vx.Codec) -> dict[str, Any]:
    n = len(codec.features)
    return dict(training_data=codec.encode(train_X), mode="classification", feature_names=codec.features, class_names=["Normal", "Attack"],
                categorical_features=codec.categorical_idx,
                categorical_names={i: codec.categories[c] for i, c in zip(codec.categorical_idx, codec.categorical)},
                kernel_width=np.sqrt(n) * vx.LIME_KERNEL_FACTOR, feature_selection="none", sample_around_instance=False, random_state=0)


def merged_quartile(training: np.ndarray, categorical_idx, feature_names, feature: str = STTL, cut: float = STTL_CUT):
    from lime.discretize import QuartileDiscretizer

    class MergedQuartile(QuartileDiscretizer):
        def bins(self, data, labels):
            bins = super().bins(data, labels)
            j = self.to_discretize.index(list(feature_names).index(feature))
            bins[j] = np.array([b for b in bins[j] if b < cut])
            return bins

    return MergedQuartile(training, categorical_idx, feature_names, labels=None, random_state=0)


def build_explainer(treatment: str, train_X: pd.DataFrame, codec: vx.Codec):
    from lime.lime_tabular import LimeTabularExplainer
    if treatment == "T0":
        return vx.build_lime_explainer(train_X, codec)
    kw = _kwargs(train_X, codec)
    if treatment == "T1":
        d = merged_quartile(kw["training_data"], codec.categorical_idx, codec.features)
        return LimeTabularExplainer(discretize_continuous=True, discretizer=d, **kw)
    if treatment == "T2":
        return LimeTabularExplainer(discretize_continuous=True, discretizer="decile", **kw)
    if treatment == "T3":
        return LimeTabularExplainer(discretize_continuous=False, **kw)
    if treatment == "T4":
        ex = vx.build_lime_explainer(train_X, codec)
        j = codec.features.index(STTL)
        vals = list(ex.feature_values[j])
        if vals != [0, 1, 2]:
            raise DISC1Error(f"sttl bin values {vals} are not the three quartile bins expected by T4")
        ex.feature_frequencies[j] = np.full(len(vals), 1.0 / len(vals))
        return ex
    raise DISC1Error(f"unknown treatment {treatment}")


def settings_hash(treatment: str, n_features: int) -> str:
    base = vx.lime_settings(n_features)
    if treatment == "T0":
        return vx.settings_hash(base)
    return vx.settings_hash({**base, "disc1_treatment": treatment, "disc1_definition": load_spec()["treatments"][treatment]["definition"]})


class Explain:
    def __init__(self, treatment, model, train_X, cache: vx.ExplanationCache):
        self.t, self.model, self.cache = treatment, model, cache
        self.codec = vx.Codec(train_X, model.features)
        self.ex = build_explainer(treatment, train_X, self.codec)
        self.settings = settings_hash(treatment, len(model.features))
        self.fresh, self.seconds = 0, []

    def key(self, row, seed):
        return self.cache.key("lime", self.model.sha256, self.model.feature_set, self.settings, int(seed), vx.vector_key(row, self.model.features))

    def __call__(self, model_key, sample, row, seed):
        k = self.key(row, seed)
        if k in self.cache.entries:
            return dict(self.cache.entries[k])
        t = time.perf_counter()
        w = self.cache.get_or_compute(k, lambda: vx.lime_weights(self.ex, self.codec, self.model.pipeline, row, int(seed)),
                                      {"explainer": "lime", "treatment": self.t, "variant": model_key, "flow": int(sample), "seed": int(seed)})
        self.fresh += 1
        self.seconds.append(time.perf_counter() - t)
        return dict(w)


# ---------------------------------------------------------------------------------------------------------------------
def context():
    spec = load_spec()
    hashes = check_inputs(spec)
    df = vd.load_official_train()
    flows = sorted(int(x) for x in g4v3.load_spec()["subsample"]["official_ids"])
    X = df.set_index("id").loc[flows, vd.feature_order()]
    train = ncv.load_v3_train(ncv.load_protocol())
    g4h = pd.read_csv(ROOT / hashes["g4_run"] / f"heldout_{KEY}.csv.gz", float_precision="round_trip")
    return spec, hashes, X, train["X"], g4h, flows


def evaluate(units: list[dict], explain, key_fn) -> tuple[pd.DataFrame, list]:
    """G4's held-out phase, unchanged in substance: D8 on 22-55 (+ part B 11-55), D14 on 401-404 for D8 candidates."""
    if not units:
        return pd.DataFrame(), []
    ev = ho.evaluate_candidates(units, explain, heldout_seeds=HELDOUT, part_b_seeds=PART_B, search_seed=SEARCH, key_fn=key_fn)
    summ = pd.DataFrame(ev["summary"])
    summ["d8_diagnostic"] = summ["exceeds_heldout_both"].astype(bool)
    flagged = [{k: u[k] for k in ("candidate_uid", "model_key", "sample_position", "original_row", "candidate_row")}
               for u in units if u["candidate_uid"] in set(summ.loc[summ["d8_diagnostic"], "candidate_uid"])]
    conf = pd.DataFrame(ho.evaluate_candidates(flagged, explain, heldout_seeds=CONFIRM, part_b_seeds=CONFIRM, search_seed=SEARCH,
                                               key_fn=key_fn)["summary"]) if flagged else pd.DataFrame()
    passed = set(conf.loc[conf["exceeds_heldout_both"].astype(bool), "candidate_uid"]) if len(conf) else set()
    summ["confirmation_evaluated"] = summ["candidate_uid"].isin({c["candidate_uid"] for c in flagged})
    summ["confirmed_d8_diagnostic"] = summ["d8_diagnostic"] & summ["candidate_uid"].isin(passed)
    if len(conf):
        summ = summ.merge(conf[["candidate_uid", "heldout_top10_jaccard_mean", "heldout_spearman_mean", "heldout_noise_top10_jaccard_min"]]
                          .rename(columns=lambda c: c if c == "candidate_uid" else f"confirm_{c}"), on="candidate_uid", how="left")
    return summ, ev["bands"]


def units_primary(g4h: pd.DataFrame, X: pd.DataFrame, flows, treatment: str, smoke: bool) -> list[dict]:
    h = g4h[g4h["sample_position"].isin(flows)]
    if smoke:
        h = h.groupby("sample_position").head(3)
    out = []
    for _, r in h.iterrows():
        f = int(r["sample_position"])
        out.append({"candidate_uid": r["candidate_uid"], "model_key": KEY, "sample_position": f, "original_row": X.loc[f].copy(),
                    "candidate_row": g4.apply_changes(X.loc[f].copy(), json.loads(r["changes_json"])),
                    "search_seed_objective": float(r["search_seed_objective"]) if treatment == "T0" else None,
                    "has_sttl_254_255": bool(X.loc[f, STTL] == 254 and json.loads(r["changes_json"]).get(STTL) is not None)})
    return out


def units_u1(X: pd.DataFrame, flows, model_key: str, model) -> tuple[list[dict], list[dict]]:
    out, skipped = [], []
    for f in flows:
        if X.loc[f, STTL] != 254:
            continue
        c = X.loc[f].copy()
        c[STTL] = 255
        p = float(model.predict_attack_proba(c.to_frame().T.infer_objects())[0])
        if p < fm.DECISION_THRESHOLD:
            skipped.append({"flow": f, "p_attack": p})
            continue
        out.append({"candidate_uid": f"U1:{model_key}:s{f}_sttl255", "model_key": model_key, "sample_position": f, "original_row": X.loc[f].copy(),
                    "candidate_row": c, "p_attack_candidate": p})
    return out, skipped


def units_u4(confirmed_uids: set, g4h: pd.DataFrame, X: pd.DataFrame, model) -> tuple[list[dict], list[dict]]:
    out, skipped = [], []
    for _, r in g4h[g4h["candidate_uid"].isin(confirmed_uids)].iterrows():
        f = int(r["sample_position"])
        ch = json.loads(r["changes_json"])
        ch.pop(STTL, None)
        c = g4.apply_changes(X.loc[f].copy(), ch)
        p = float(model.predict_attack_proba(c.to_frame().T.infer_objects())[0])
        if p < fm.DECISION_THRESHOLD:
            skipped.append({"candidate_uid": r["candidate_uid"], "p_attack": p})
            continue
        out.append({"candidate_uid": f"U4:{r['candidate_uid']}", "model_key": KEY, "sample_position": f, "original_row": X.loc[f].copy(),
                    "candidate_row": c, "p_attack_candidate": p})
    return out, skipped


# ---------------------------------------------------------------------------------------------------------------------
def init_run(smoke: bool = False) -> Path:
    spec, hashes, X, train_X, g4h, flows = context()
    if not spec["status"].startswith("APPROVED"):
        raise DISC1Error("DISC-1 spec not approved")
    model = fm.load_final_model("random_forest", "full42")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run = OUTPUT_ROOT / f"disc1_{'smoke_' if smoke else ''}{stamp}"
    run.mkdir(parents=True)
    header = {"spec_sha256": sha(SPEC_PATH), "code_sha256": {p: sha(ROOT / p) for p in TOUCHED_CODE}, "model_sha256": model.sha256,
              "inputs_sha256": hashes, "smoke": smoke, "flows": flows,
              "settings_hash": {t: settings_hash(t, len(model.features)) for t in TREATMENTS}}
    rn.atomic_write_text(run / "run_config.json", rn.dumps({"header": header, "label": spec["label"], "official_test_used": False}))
    return run


def _check_header(run: Path, spec, hashes):
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    if cfg["inputs_sha256"] != hashes or cfg["spec_sha256"] != sha(SPEC_PATH) or any(sha(ROOT / p) != h for p, h in cfg["code_sha256"].items()):
        raise DISC1Error("run header differs from the current inputs/code")
    return cfg


def run_treatment(run: Path, treatment: str, log=print) -> dict[str, Any]:
    spec, hashes, X, train_X, g4h, flows = context()
    cfg = _check_header(run, spec, hashes)
    smoke = cfg["smoke"]
    flows = flows[:2] if smoke else flows
    model = fm.load_final_model("random_forest", "full42")
    key_fn = lambda r: vx.vector_key(r, vd.feature_order())  # noqa: E731
    ex = Explain(treatment, model, train_X, vx.ExplanationCache(run / f"cache_{treatment}.jsonl"))
    t0 = time.perf_counter()
    out = {"treatment": treatment}
    prim = units_primary(g4h, X, flows, treatment, smoke)
    summ, bands = evaluate(prim, ex, key_fn)
    rn.atomic_write_csv_gz(run / f"primary_{treatment}.csv.gz", summ.to_dict("records"))
    rn.atomic_write_csv_gz(run / f"bands_primary_{treatment}.csv.gz", bands)
    out["primary"] = {"candidates": int(len(summ)), "d8": int(summ["d8_diagnostic"].sum()), "confirmed": int(summ["confirmed_d8_diagnostic"].sum()),
                      "flows_confirmed": sorted(int(f) for f in summ.loc[summ["confirmed_d8_diagnostic"], "sample_position"].unique())}
    log(f"[{treatment}] primary {out['primary']['confirmed']} confirmed, {len(out['primary']['flows_confirmed'])} flows, {time.perf_counter() - t0:.0f}s")
    u1, sk1 = units_u1(X, flows, KEY, model)
    s1, _ = evaluate(u1, ex, key_fn)
    rn.atomic_write_csv_gz(run / f"u1_{treatment}.csv.gz", s1.to_dict("records"))
    out["u1"] = {"units": len(u1), "skipped_not_detected": sk1, "d8": int(s1["d8_diagnostic"].sum()) if len(s1) else 0,
                 "confirmed": int(s1["confirmed_d8_diagnostic"].sum()) if len(s1) else 0}
    if treatment == "T0":
        frozen_conf = set(g4h.loc[g4h["confirmed_d8_diagnostic"].astype(bool) & g4h["sample_position"].isin(flows), "candidate_uid"])
        u4, sk4 = units_u4(frozen_conf, g4h, X, model)
        s4, _ = evaluate(u4, ex, key_fn)
        rn.atomic_write_csv_gz(run / "u4_T0.csv.gz", s4.to_dict("records"))
        out["u4"] = {"label": "OUTCOME-SELECTED DIAGNOSTIC", "units": len(u4), "skipped_not_detected": sk4,
                     "d8": int(s4["d8_diagnostic"].sum()) if len(s4) else 0, "confirmed": int(s4["confirmed_d8_diagnostic"].sum()) if len(s4) else 0,
                     "flows_confirmed": sorted(int(f) for f in s4.loc[s4["confirmed_d8_diagnostic"], "sample_position"].unique()) if len(s4) else []}
    if treatment in ("T0", "T1"):                                   # exploratory: other models' own LIME, U1 only
        for mk in ("xgboost", "mlp"):
            m2 = fm.load_final_model(mk, "full42")
            k2 = f"{mk}_full42"
            ex2 = Explain(treatment, m2, train_X, ex.cache)
            u, sk = units_u1(X, flows, k2, m2)
            s, _ = evaluate(u, ex2, key_fn)
            rn.atomic_write_csv_gz(run / f"u1_{k2}_{treatment}.csv.gz", s.to_dict("records"))
            out[f"u1_{k2}"] = {"label": "EXPLORATORY", "units": len(u), "skipped_not_detected": sk,
                               "d8": int(s["d8_diagnostic"].sum()) if len(s) else 0, "confirmed": int(s["confirmed_d8_diagnostic"].sum()) if len(s) else 0}
            ex.fresh += ex2.fresh
            ex.seconds += ex2.seconds
    out.update({"new_lime_calls": ex.fresh, "median_seconds_per_lime": float(np.median(ex.seconds)) if ex.seconds else None,
                "cache_entries": len(ex.cache.entries), "seconds": round(time.perf_counter() - t0, 1),
                "model_sha256_after_run": fm.file_sha256(fm.model_path("random_forest", "full42")), "official_test_used": False,
                "finished_utc": datetime.now(timezone.utc).isoformat()})
    rn.atomic_write_text(run / f"status_{treatment}.json", rn.dumps(out))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def decide(S0: set, ST: set) -> dict[str, Any]:
    b, c = len(S0 - ST), len(ST - S0)
    kept = len(S0 & ST)
    p = mcnemar_exact(b, c)
    if p < 0.05 and kept <= len(S0) // 4 and c <= 1:
        verdict = "supported"
    elif kept >= math.ceil(3 * len(S0) / 4) or len(ST) >= len(S0):
        verdict = "not_supported"
    else:
        verdict = "inconclusive"
    return {"b_lost": b, "c_new": c, "kept": kept, "n_T0": len(S0), "n_T": len(ST), "mcnemar_exact_p": p, "verdict": verdict}


def t0_gate(run: Path, g4h: pd.DataFrame, flows, smoke: bool = False) -> dict[str, Any]:
    t0 = pd.read_csv(run / "primary_T0.csv.gz", float_precision="round_trip").set_index("candidate_uid")
    fr = g4h[g4h["sample_position"].isin(flows)].set_index("candidate_uid")
    if smoke:
        fr = fr[fr.index.isin(t0.index)]
    if set(t0.index) != set(fr.index):
        return {"passed": False, "reason": "candidate sets differ"}
    fr = fr.loc[t0.index]
    bad = {}
    for col in ("d8_diagnostic", "confirmation_evaluated", "confirmed_d8_diagnostic"):
        n = int((t0[col].astype(bool) != fr[col].astype(bool)).sum())
        if n:
            bad[col] = n
    maxdiff = {}
    for col in ("heldout_top10_jaccard_mean", "heldout_spearman_mean", "heldout_noise_top10_jaccard_min"):
        d = float((t0[col] - fr[col]).abs().max())
        maxdiff[col] = d
        if d > GATE_TOL:
            bad[col] = d
    return {"passed": not bad, "mismatches": bad, "max_abs_diff": maxdiff, "candidates": int(len(t0))}


def analyze(run: Path) -> dict[str, Any]:
    spec, hashes, X, train_X, g4h, flows = context()
    cfg = _check_header(run, spec, hashes)
    flows = flows[:2] if cfg["smoke"] else flows
    done = [t for t in TREATMENTS if (run / f"status_{t}.json").exists()]
    gate = t0_gate(run, g4h, flows, cfg["smoke"]) if "T0" in done else {"passed": False, "reason": "T0 not run"}
    res = {"label": spec["label"], "treatments_done": done, "t0_reproduction_gate": gate}
    if not gate["passed"]:
        res["state"] = "stopped_at_T0_gate"
        rn.atomic_write_text(run / "analysis.json", rn.dumps(res))
        return res
    prim = {t: pd.read_csv(run / f"primary_{t}.csv.gz", float_precision="round_trip") for t in done}
    S = {t: set(int(f) for f in d.loc[d["confirmed_d8_diagnostic"].astype(bool), "sample_position"].unique()) for t, d in prim.items()}
    n = len(flows)
    res["flows"] = {t: {"flows_confirmed": sorted(S[t]), "count": len(S[t]), "of": n, "wilson95": wilson(len(S[t]), n)} for t in done}
    sttl62 = [f for f in flows if X.loc[f, STTL] == 62]
    res["candidates"] = {t: {"confirmed": int(d["confirmed_d8_diagnostic"].sum()), "d8": int(d["d8_diagnostic"].sum()),
                             "confirmed_with_sttl_254_255": int((d["confirmed_d8_diagnostic"].astype(bool) & d["has_sttl_254_255"].astype(bool)).sum()),
                             "confirmed_without": int((d["confirmed_d8_diagnostic"].astype(bool) & ~d["has_sttl_254_255"].astype(bool)).sum()),
                             "negative_control_sttl62_flows_confirmed": int(d.loc[d["sample_position"].isin(sttl62), "confirmed_d8_diagnostic"].sum())}
                         for t, d in prim.items()}
    dec = {}
    if "T1" in done:
        dec["H_cross_T1_vs_T0"] = decide(S["T0"], S["T1"])
    if "T4" in done:
        d4 = decide(S["T0"], S["T4"])
        if d4["verdict"] == "supported":
            if "T2" in done:
                kept2 = len(S["T0"] & S["T2"])
                d4["specificity"] = "rarity_specific" if kept2 >= math.ceil(len(S["T0"]) / 2) else "supported_specificity_unclear"
                d4["T2_kept"] = kept2
            else:
                d4["specificity"] = "T2 not run"
        dec["H_rare_T4_vs_T0"] = d4
    for t in ("T2", "T3"):
        if t in done:
            dec[f"{t}_vs_T0_descriptive"] = decide(S["T0"], S[t])
    res["decisions"] = dec
    res["status"] = {t: json.loads((run / f"status_{t}.json").read_text(encoding="utf-8")) for t in done}
    res["sttl_rank"] = sttl_ranks(run, done, prim, X)
    res["state"] = "complete" if set(done) == set(TREATMENTS) else "partial"
    rn.atomic_write_text(run / "analysis.json", rn.dumps(res))
    return res


def sttl_ranks(run: Path, done, prim, X) -> dict[str, Any]:
    """Median rank (1 = top) of sttl in the held-out explanations of originals and of confirmed-under-T0 candidates."""
    model = fm.load_final_model("random_forest", "full42")
    t0uids = set(prim["T0"].loc[prim["T0"]["confirmed_d8_diagnostic"].astype(bool), "candidate_uid"])
    g4h = pd.read_csv(ROOT / json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]["inputs_sha256"]["g4_run"]
                      / f"heldout_{KEY}.csv.gz", float_precision="round_trip").set_index("candidate_uid")
    out = {}
    for t in done:
        cache = vx.ExplanationCache(run / f"cache_{t}.jsonl")
        st = settings_hash(t, len(model.features))
        def rank(row, s):
            k = cache.key("lime", model.sha256, model.feature_set, st, s, vx.vector_key(row, model.features))
            w = cache.entries.get(k)
            return None if w is None else vx.ranked(w).index(STTL) + 1
        ro, rc = [], []
        for f in sorted(set(prim["T0"]["sample_position"])):
            ro += [r for r in (rank(X.loc[f], s) for s in HELDOUT) if r is not None]
        for uid in t0uids:
            f = int(g4h.loc[uid, "sample_position"])
            row = g4.apply_changes(X.loc[f].copy(), json.loads(g4h.loc[uid, "changes_json"]))
            rc += [r for r in (rank(row, s) for s in HELDOUT) if r is not None]
        out[t] = {"originals_median_rank": float(np.median(ro)) if ro else None, "t0_confirmed_candidates_median_rank": float(np.median(rc)) if rc else None,
                  "n_orig": len(ro), "n_cand": len(rc)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--treatment", choices=TREATMENTS)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    if a.smoke:
        run = init_run(smoke=True)
        for t in ("T0", "T1"):
            print(json.dumps(run_treatment(run, t), default=str)[:1500])
        print(json.dumps(analyze(run), default=str)[:3000])
        print(run)
    elif a.init:
        print(init_run())
    elif a.treatment:
        print(json.dumps(run_treatment(Path(a.run), a.treatment), default=str)[:3000])
    elif a.analyze:
        print(json.dumps(analyze(Path(a.run)), default=str)[:6000])
    else:
        ap.error("choose --init, --treatment, --analyze or --smoke")


if __name__ == "__main__":
    main()
