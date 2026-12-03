"""DEF-2 non-adaptive screening evaluation (specification: docs/defense_calibration_cp2_cp3_rev.md, revision 2).

    python experiments/run_guarded.py experiments/unsw_v3_def2.py --phase draw
    python experiments/run_guarded.py experiments/unsw_v3_def2.py --phase calibrate --run <run_dir>
    python experiments/run_guarded.py experiments/unsw_v3_def2.py --phase evaluate  --run <run_dir>
    python experiments/run_guarded.py experiments/unsw_v3_def2.py --smoke

Phases are separate so that each output is frozen and hashed before the next phase reads anything new:
  draw       pools (CP-2), disjoint parts C_fit / C_cal / V per model and stratum, audit A-1..A-8; no scores.
  calibrate  screening scores on C_fit and C_cal only; transform T fitted on C_fit; PAC thresholds on C_cal;
             thresholds.json written and hashed. V and the manipulated candidates are not scored.
  evaluate   requires the frozen thresholds; scores V (untouched clean alerts, per stratum) and the existing
             manipulated candidates; writes the results. Nothing is re-fitted.
--smoke runs all three phases on stand-in data from the frozen attack sample (never the calibration pool) with
small sizes and a loosened alpha, to test the code path and time the end-to-end screening; its numbers mean nothing.

Amendment DEF2-A1 (Nov 20, 2026; docs/def2_readiness.md section 12), after the first calibration failed on a flow whose
protocol value never occurs on the training side:
  * eligibility: a clean alert enters a pool only if the frozen screening pipeline can encode it (every categorical value is
    a training category of the LIME codec and every numeric feature is finite); excluded ids are recorded per model and
    stratum. Every set that is screened is checked again before any scoring and the run stops if one row fails.
  * calibration writes one atomic checkpoint per model (scores + identities + hashes) and always computes the transform
    and thresholds from the re-read checkpoint, so a resumed run gives exactly the same output as an uninterrupted one;
    an incompatible, tampered or partial checkpoint is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

PROTOCOL_V3 = ROOT / "experiments" / "step6_protocol_v3.json"
RUNS = ROOT / "results" / "v3_runs_def2"
SMOKE = ROOT / "results" / "v3_prep" / "def2_smoke"
G4_PRIMARY = ROOT / "results" / "v3_runs_g4" / "g4v3_primary_20261119_045238"
E0_RUN = ROOT / "results" / "v3_runs_e0" / "e0_budgetA_20261118_204015"
MODELS = ("random_forest", "xgboost", "mlp")
TREES = ("random_forest", "xgboost")
TRANSFER_FLOW = 74771
DRAW_SEED = 7301
SCREEN_SEEDS = (501, 502, 503, 504)
ALPHA, DELTA_G = 0.05, 0.025
TIERS = [("full", 499, (100, 199, 200)), ("reduced", 299, (50, 149, 100)), ("minimum", 180, None)]
# physical_v1 edits sbytes/spkts and repairs these derived features; a pool vector that equals an excluded flow on every
# other feature could be one of its E0/G1 lattice candidates (audit A-4)
PHYSICAL_V1_TOUCHED = {"sbytes", "spkts", "smean", "dmean", "rate", "sload", "dload", "tcprtt"}
NEAR_MISSES_PER_MODEL = 20
RUNNER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class ReliabilityStop(SystemExit):
    pass


class EncodingStop(SystemExit):
    """A row that is about to be screened cannot be encoded by the frozen pipeline (amendment DEF2-A1)."""


CKPT_DIR = "calibration_checkpoints"


# ---------- small helpers ----------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> str:
    text = json.dumps(obj, indent=1, default=str)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256_bytes(text.encode("utf-8"))


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def clopper_pearson(k: int, n: int) -> list:
    from scipy.stats import beta
    if n == 0:
        return [None, None]
    return [round(0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 5),
            round(1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)), 5)]


def pac_k(n: int, alpha: float = ALPHA, delta: float = DELTA_G):
    """Smallest k <= n with P(Bin(n, 1 - alpha) >= k) <= delta, or None if infeasible."""
    for k in range(1, n + 1):
        if binom(n, 1 - alpha).sf(k - 1) <= delta:
            return k
    return None


def tier(m: int) -> dict:
    for name, need, sizes in TIERS:
        if m >= need:
            if sizes is None:
                fit, cal = m // 5, 2 * m // 5
                sizes = (fit, cal, m - fit - cal)
            return {"tier": name, "c_fit": sizes[0], "c_cal": sizes[1], "v": sizes[2]}
    return {"tier": "infeasible", "c_fit": 0, "c_cal": 0, "v": 0}


def allocate(n: int, counts: dict) -> dict:
    """Largest-remainder proportional allocation of n over categories (ties: sorted category name)."""
    total = sum(counts.values())
    if n >= total:
        return dict(counts)
    exact = {c: n * counts[c] / total for c in counts}
    k = {c: int(np.floor(exact[c])) for c in counts}
    left = n - sum(k.values())
    for c in sorted(counts, key=lambda c: (-(exact[c] - k[c]), c))[:left]:
        k[c] += 1
    return {c: min(k[c], counts[c]) for c in counts}


# ---------- transform T and thresholds (CP-3, sections 2.2-2.3) ----------
class Transform:
    def __init__(self, fit_scores: pd.DataFrame):
        self.cols = list(fit_scores.columns)
        self.fit = {c: np.sort(fit_scores[c].to_numpy(float)) for c in self.cols}
        self.max = {c: float(self.fit[c][-1]) for c in self.cols}
        self.degenerate = [c for c in self.cols if self.fit[c][0] == self.fit[c][-1]]

    def u(self, col: str, s: np.ndarray) -> np.ndarray:
        f = self.fit[col]
        return np.searchsorted(f, s, side="right") / len(f) + np.maximum(0.0, s - self.max[col])

    def T(self, scores: pd.DataFrame) -> np.ndarray:
        return np.max(np.column_stack([self.u(c, scores[c].to_numpy(float)) for c in self.cols]), axis=1)

    def state(self) -> dict:
        return {"columns": self.cols, "fit_sorted": {c: self.fit[c].tolist() for c in self.cols}, "degenerate": self.degenerate}


def thresholds(t_cal: dict, alpha: float = ALPHA, delta: float = DELTA_G) -> dict:
    out = {}
    for g, t in t_cal.items():
        t = np.sort(np.asarray(t, float))
        k = pac_k(len(t), alpha, delta)
        out[g] = {"n": int(len(t)), "k": k, "tau": (float(t[k - 1]) if k else None)}
    taus = [v["tau"] for v in out.values()]
    out["deployed_tau"] = None if any(x is None for x in taus) else max(taus)
    return out


# ---------- encoding compatibility (amendment DEF2-A1) ----------
def screenable_mask(codec, X: pd.DataFrame) -> pd.Series:
    """True where the frozen screening pipeline can encode the row: every categorical value of the LIME codec is a
    training category and every numeric feature is finite. General rule; no flow is named."""
    ok = pd.Series(True, index=X.index)
    for c in codec.categorical:
        ok &= X[c].astype(str).isin(codec.categories[c])
    num = [f for f in codec.features if f not in codec.categorical]
    ok &= pd.Series(np.isfinite(X[num].to_numpy(dtype=float)).all(axis=1), index=X.index)
    return ok


def require_screenable(codec, X: pd.DataFrame, what: str) -> None:
    ok = screenable_mask(codec, X)
    if not ok.all():
        raise EncodingStop(f"{what}: {int((~ok).sum())} row(s) cannot be encoded by the frozen pipeline: "
                           f"{[str(i) for i in X.index[~ok.to_numpy()]][:20]}; stopping before scoring (DEF2-A1)")
    codec.encode(X)   # the codec itself must accept the whole set


def preflight_parts(parts: dict, Xall: pd.DataFrame, codecs: dict, names=("c_fit", "c_cal", "v")) -> dict:
    """Check every drawn part before any scoring; raises EncodingStop on the first set with an unencodable row."""
    out = {}
    for key, ps in parts["parts"].items():
        m = key.split("|")[0]
        for n in names:
            ids = ps[n]["ids"]
            require_screenable(codecs[m], Xall.loc[ids], f"{key}:{n}")
            out[f"{key}:{n}"] = len(ids)
    return out


# ---------- calibration checkpoints (amendment DEF2-A1) ----------
def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_checkpoint(directory: Path, identity: dict, payload: dict) -> str:
    directory.mkdir(exist_ok=True)
    m = identity["model"]
    text = json.dumps({"identity": identity, **payload}, indent=1, default=str)
    h = sha256_bytes(text.encode("utf-8"))
    _atomic_write(directory / f"{m}.json", text)
    _atomic_write(directory / f"{m}.sha256", h + "\n")
    return h


def load_checkpoint(directory: Path, identity: dict):
    """None if no checkpoint exists for this model; the payload if it is complete and matches identity exactly;
    otherwise refuses (SystemExit). Never repairs or reuses part of a checkpoint."""
    m = identity["model"]
    j, s = directory / f"{m}.json", directory / f"{m}.sha256"
    if not j.exists() and not s.exists():
        return None
    if not (j.exists() and s.exists()):
        raise SystemExit(f"partial checkpoint for {m} in {directory}; refusing to resume")
    text = j.read_text(encoding="utf-8")
    if sha256_bytes(text.encode("utf-8")) != s.read_text(encoding="utf-8").strip():
        raise SystemExit(f"checkpoint for {m} does not match its hash; refusing to resume")
    body = json.loads(text)
    if body.get("identity") != json.loads(json.dumps(identity, default=str)):
        raise SystemExit(f"checkpoint for {m} was made under a different identity; refusing to resume")
    fit = pd.DataFrame(body["fit_scores"]).set_index("key")
    cal = {g: pd.DataFrame(r).set_index("key") for g, r in body["cal_scores"].items()}
    if list(fit.index) != identity["fit_ids"] or any(list(cal[g].index) != ids for g, ids in identity["cal_ids"].items()) \
            or set(cal) != set(identity["cal_ids"]):
        raise SystemExit(f"checkpoint for {m} is incomplete or out of order; refusing to resume")
    return {"fit": fit, "cal": cal, "timing": body["timing"], "sha256": s.read_text(encoding="utf-8").strip()}


# ---------- data ----------
def load_context():
    protocol = ncv.load_protocol()
    v3 = json.loads(PROTOCOL_V3.read_text(encoding="utf-8"))
    df = vd.load_official_train()
    s = protocol["data"]["split"]
    split = vd.disjoint_split(df, s["validation_fraction"], s["seed"], label_conflicts=protocol["data"]["label_conflict_rule"])
    sample = vs.load_frozen_sample(v3)
    return protocol, v3, df, split, sample


def pools(df, split, sample, v3, train_X) -> tuple[dict, dict]:
    info = split["info"]
    val = info.iloc[np.sort(split["validation"])].copy()
    feats = vd.feature_order()
    Xv = df.iloc[val["row"].to_numpy()][feats]
    val["is_tcp"] = (df.iloc[val["row"].to_numpy()]["proto"] == "tcp").to_numpy()
    val["vector_sha256"] = [vx.vector_key(r, feats) for _, r in Xv.iterrows()]
    x_ids = set(sample["id"].astype(int)) | set(v3["attack_sample"]["excluded_v2_pilot_official_ids"]) | {TRANSFER_FLOW}
    x_groups = set(info.loc[info["id"].isin(x_ids), "group_id"])
    other = [f for f in feats if f not in PHYSICAL_V1_TOUCHED]
    x_rows = df.set_index("id").loc[sorted(x_ids), feats]
    x_other = {vx.vector_key(r, other) for _, r in x_rows.iterrows()}
    val["near_X"] = [vx.vector_key(r, other) in x_other for _, r in Xv.iterrows()]
    val["in_X"] = val["id"].isin(x_ids) | val["group_id"].isin(x_groups)
    train_hashes = set(info["hash"].to_numpy()[split["train"]])
    out, meta = {}, {"x_ids": sorted(int(i) for i in x_ids), "x_groups": len(x_groups),
                     "near_X_rows_excluded": int((val["near_X"] & ~val["in_X"]).sum())}
    meta["unencodable_excluded"] = {}
    for m in MODELS:
        model = fm.load_final_model(m, "full42")
        codec = vx.Codec(train_X, model.features)
        alert = model.predict_attack_proba(Xv) >= fm.DECISION_THRESHOLD
        enc = screenable_mask(codec, Xv.set_axis(val.index)).to_numpy()
        v = val[alert & ~val["in_X"] & ~val["near_X"] & enc]
        for g, lab in (("A", 1), ("N", 0)):
            gone = val[alert & ~val["in_X"] & ~val["near_X"] & ~enc & (val["label"] == lab)]
            meta["unencodable_excluded"][f"{m}|{g}"] = {"rows": int(len(gone)), "groups": int(gone["group_id"].nunique()),
                                                         "ids": sorted(int(i) for i in gone["id"])}
            p = v[v["label"] == lab].sort_values("id").drop_duplicates("group_id", keep="first")
            assert not p["hash"].isin(train_hashes).any(), "pool vector shared with the training side"
            out[(m, g)] = p[["id", "row", "group_id", "hash", "vector_sha256", "attack_cat", "is_tcp", "label"]].reset_index(drop=True)
    return out, meta


def draw_parts(pool: pd.DataFrame, sizes: tuple, rng: np.random.Generator, stratify: bool) -> dict:
    left = pool.copy()
    parts = {}
    for name, n in zip(("c_fit", "c_cal", "v"), sizes):
        if stratify:
            alloc = allocate(n, left.groupby("attack_cat").size().to_dict())
            ids = []
            for cat in sorted(alloc):
                cand = np.sort(left.loc[left["attack_cat"] == cat, "id"].to_numpy())
                if alloc[cat]:
                    ids += [int(i) for i in rng.choice(cand, size=alloc[cat], replace=False)]
        else:
            ids = [int(i) for i in rng.choice(np.sort(left["id"].to_numpy()), size=n, replace=False)]
        parts[name] = left[left["id"].isin(ids)].sort_values("id")
        left = left[~left["id"].isin(ids)]
    return parts


def audit(parts: dict, x_ids: set, train_hashes: set, unscreenable_ids: set = frozenset()) -> dict:
    out = {}
    all_ids, all_vec = [], []
    for key, ps in parts.items():
        ids = {n: set(p["id"]) for n, p in ps.items()}
        vec = {n: set(p["vector_sha256"]) for n, p in ps.items()}
        names = list(ids)
        out[f"{key}:A-1_disjoint"] = all(not (ids[a] & ids[b]) and not (vec[a] & vec[b]) for i, a in enumerate(names) for b in names[i + 1:])
        out[f"{key}:A-2_not_in_X"] = all(not (ids[n] & x_ids) for n in names)
        out[f"{key}:A-3_not_train"] = all(not set(ps[n]["hash"]).intersection(train_hashes) for n in names)
        out[f"{key}:A-9_screenable"] = all(not (ids[n] & unscreenable_ids) for n in names)
        all_ids += [i for n in names for i in ids[n]]
        all_vec += [v for n in names for v in vec[n]]
    out["ok"] = all(v for k, v in out.items() if k != "ok")
    return out


def screen(m: str, model, lime, codec, tex, kind, X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, row in X.iterrows():
        w = [vx.lime_weights(lime, codec, model.pipeline, row, s) for s in SCREEN_SEEDS]
        pm = [vx.pair_metrics(w[i], w[j]) for i in range(4) for j in range(i + 1, 4)]
        r = {"key": idx, "S1a": 1 - float(np.mean([p["top10_jaccard"] for p in pm])),
             "S1b": (1 - float(np.mean([p["spearman_rho"] for p in pm]))) / 2}
        if tex is not None:
            mean_lime = {f: float(np.mean([wi[f] for wi in w])) for f in w[0]}
            (sw,), (gap,) = vx.shap_weights(m, model.pipeline, tex, kind, row.to_frame().T.infer_objects(), model.features,
                                            return_gaps=True, on_excess="flag")
            q = vx.pair_metrics(sw, mean_lime)
            if not gap <= vx.ADDITIVITY_TOL:   # approved decision I-4: stop and report
                raise ReliabilityStop(f"TreeSHAP additivity gap {gap} > {vx.ADDITIVITY_TOL} for {m} row {idx}; stopping (I-4)")
            r.update({"S2a": 1 - q["top10_jaccard"], "S2b": (1 - q["spearman_rho"]) / 2, "shap_gap": float(gap),
                      "shap_reliable": True})
        rows.append(r)
    return pd.DataFrame(rows).set_index("key")


def explainers(m: str, train_X):
    model = fm.load_final_model(m, "full42")
    codec = vx.Codec(train_X, model.features)
    lime = vx.build_lime_explainer(train_X, codec)
    tex = kind = None
    if m in TREES:
        tex, kind = vx.build_tree_explainer(m, model.pipeline, vx.shap_background(train_X, model.pipeline))
    return model, lime, codec, tex, kind


def score_cols(m: str) -> list:
    return ["S1a", "S1b", "S2a", "S2b"] if m in TREES else ["S1a", "S1b"]


def g4_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Existing G4 primary RF candidates rebuilt from their stored changes: D14-confirmed and D8-only, kept separate."""
    h = pd.read_csv(G4_PRIMARY / "heldout_random_forest_full42.csv.gz", float_precision="round_trip")
    d8 = h["d8_diagnostic"].astype(str).str.lower() == "true"
    d14 = h["confirmed_d8_diagnostic"].astype(str).str.lower() == "true"
    h = h[d8].copy()
    h["set"] = np.where(d14[d8], "g4_rf_d14_confirmed", "g4_rf_d8_only")
    X = df.set_index("id")[vd.feature_order()]
    rows = {}
    for r in h.itertuples():
        x = X.loc[int(r.sample_position)].copy()
        for f, v in json.loads(r.changes_json).items():
            x[f] = v
        rows[r.candidate_uid] = x
    return h[["candidate_uid", "sample_position", "set"]], pd.DataFrame(rows).T[vd.feature_order()].infer_objects()


# ---------- phases ----------
def phase_draw(run: Path, smoke: bool) -> None:
    protocol, v3, df, split, sample = load_context()
    if smoke:
        st = sample.sort_values("id").reset_index(drop=True)
        info = split["info"].set_index("id")
        st = st.assign(row=info.loc[st["id"], "row"].to_numpy(), hash=info.loc[st["id"], "hash"].to_numpy(),
                       label=1, vector_sha256=st["vector_sha256"])
        P = {(m, g): (st.iloc[:120] if g == "A" else st.iloc[120:240]).reset_index(drop=True) for m in MODELS for g in ("A", "N")}
        meta, sizes = {"smoke": True, "x_ids": []}, {"c_fit": 10, "c_cal": 20, "v": 10}
    else:
        train_X = ncv.load_v3_train(protocol)["X"]
        P, meta = pools(df, split, sample, v3, train_X)
        sizes = None
    parts, plan = {}, {}
    for (m, g), p in P.items():
        t = {"tier": "smoke", **sizes} if smoke else tier(len(p))
        plan[f"{m}|{g}"] = {"pool": int(len(p)), **t}
        if t["tier"] == "infeasible":
            continue
        rng = np.random.default_rng(DRAW_SEED)
        parts[f"{m}|{g}"] = draw_parts(p, (t["c_fit"], t["c_cal"], t["v"]), rng, stratify=(g == "A" and not smoke))
    train_hashes = set(split["info"]["hash"].to_numpy()[split["train"]])
    unscreenable = {i for e in meta.get("unencodable_excluded", {}).values() for i in e["ids"]}
    au = audit(parts, set(meta.get("x_ids", [])), train_hashes, unscreenable) if not smoke else {"ok": True, "smoke": True}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "spec": "docs/defense_calibration_cp2_cp3_rev.md (rev 2) + amendment DEF2-A1",
                "draw_seed": DRAW_SEED, "runner_sha256": RUNNER_SHA256, "plan": plan, "meta": meta, "audit": au,
                "parts": {k: {n: {"ids": [int(i) for i in p["id"]], "vector_sha256": list(p["vector_sha256"]),
                                  "by_category": p["attack_cat"].value_counts().sort_index().to_dict()} for n, p in ps.items()}
                          for k, ps in parts.items()},
                "official_test_used": False, "scores_computed": 0}
    if not au["ok"]:
        raise SystemExit(f"audit failed: {au}")
    h = write_json(run / "parts.json", manifest)
    (run / "parts.sha256").write_text(h + "\n", encoding="utf-8")
    print(json.dumps({"plan": plan, "audit": au, "parts_sha256": h}, indent=1))


def load_parts(run: Path) -> dict:
    text = (run / "parts.json").read_text(encoding="utf-8")
    if sha256_bytes(text.encode("utf-8")) != (run / "parts.sha256").read_text(encoding="utf-8").strip():
        raise SystemExit("parts.json changed after the draw")
    return json.loads(text)


def phase_calibrate(run: Path, alpha: float) -> None:
    if (run / "thresholds.json").exists():
        raise SystemExit("thresholds already frozen")
    parts = load_parts(run)
    if parts.get("runner_sha256") != RUNNER_SHA256:
        raise SystemExit("runner changed since the draw")
    protocol, v3, df, split, sample = load_context()
    train_X = ncv.load_v3_train(protocol)["X"]
    Xall = df.set_index("id")[vd.feature_order()]
    parts_sha = (run / "parts.sha256").read_text(encoding="utf-8").strip()
    # DEF2-A1: every drawn part (C_fit, C_cal and V) must be encodable before anything is scored
    codecs = {m: vx.Codec(train_X, fm.load_final_model(m, "full42").features) for m in MODELS}
    preflight = preflight_parts(parts, Xall, codecs)
    ckdir = run / CKPT_DIR
    res, timing, ck_sha, resumed = {}, {}, {}, []
    for m in MODELS:
        keys = [f"{m}|{g}" for g in ("A", "N") if f"{m}|{g}" in parts["parts"]]
        if len(keys) < 2:
            res[m] = {"status": "infeasible"}
            continue
        model = fm.load_final_model(m, "full42")
        fit_ids = sum((parts["parts"][k]["c_fit"]["ids"] for k in keys), [])
        identity = {"model": m, "model_sha256": model.sha256, "runner_sha256": RUNNER_SHA256, "parts_sha256": parts_sha,
                    "lime_settings_sha256": vx.settings_hash(vx.lime_settings(len(model.features))),
                    "screen_seeds": list(SCREEN_SEEDS), "additivity_tol": vx.ADDITIVITY_TOL, "fit_ids": [int(i) for i in fit_ids],
                    "cal_ids": {k.split("|")[1]: [int(i) for i in parts["parts"][k]["c_cal"]["ids"]] for k in keys}}
        ck = load_checkpoint(ckdir, identity)
        if ck is None:
            model, lime, codec, tex, kind = explainers(m, train_X)
            t0 = time.perf_counter()
            sf = screen(m, model, lime, codec, tex, kind, Xall.loc[fit_ids])
            cal = {g: screen(m, model, lime, codec, tex, kind, Xall.loc[ids]) for g, ids in identity["cal_ids"].items()}
            n_scr = int(len(sf) + sum(len(c) for c in cal.values()))
            sec = time.perf_counter() - t0
            write_checkpoint(ckdir, identity, {
                "fit_scores": sf.reset_index().to_dict("records"),
                "cal_scores": {g: c.reset_index().to_dict("records") for g, c in cal.items()},
                "timing": {"screenings": n_scr, "seconds": round(sec, 1), "seconds_per_screening": round(sec / n_scr, 3)}})
            ck = load_checkpoint(ckdir, identity)
        else:
            resumed.append(m)
        # the transform and thresholds are always computed from the re-read checkpoint (identical with or without resume)
        sf, cal, timing[m], ck_sha[m] = ck["fit"], ck["cal"], ck["timing"], ck["sha256"]
        cols = score_cols(m)
        unreliable = int((~sf.get("shap_reliable", pd.Series(True, index=sf.index))).sum() +
                         sum(int((~c.get("shap_reliable", pd.Series(True, index=c.index))).sum()) for c in cal.values()))
        tr = Transform(sf[cols])
        th = thresholds({g: tr.T(c[cols]) for g, c in cal.items()}, alpha=alpha)
        res[m] = {"columns": cols, "transform": tr.state(), "thresholds": th, "shap_unreliable_rows": unreliable,
                  "fit_scores": sf.reset_index().to_dict("records"),
                  "cal_scores": {g: c.reset_index().to_dict("records") for g, c in cal.items()}}
    frozen = {"alpha": alpha, "delta_per_stratum": DELTA_G, "runner_sha256": RUNNER_SHA256, "rule": "PAC order statistic per stratum; tau = max(tau_A, tau_N); flag if T > tau",
              "parts_sha256": parts_sha, "models": res, "timing": timing,
              "preflight_encodable_sets": preflight, "checkpoint_sha256": ck_sha, "resumed_from_checkpoint": resumed}
    h = write_json(run / "thresholds.json", frozen)
    (run / "thresholds.sha256").write_text(h + "\n", encoding="utf-8")
    print(json.dumps({m: (r.get("thresholds"), r.get("transform", {}).get("degenerate")) for m, r in res.items()}, indent=1, default=str))
    print(json.dumps(timing))


def phase_evaluate(run: Path, smoke: bool) -> None:
    parts = load_parts(run)
    text = (run / "thresholds.json").read_text(encoding="utf-8")
    if sha256_bytes(text.encode("utf-8")) != (run / "thresholds.sha256").read_text(encoding="utf-8").strip():
        raise SystemExit("thresholds.json changed after freezing")
    frozen = json.loads(text)
    if frozen.get("runner_sha256") != RUNNER_SHA256 or parts.get("runner_sha256") != RUNNER_SHA256:
        raise SystemExit("runner changed since the draw or calibration")
    protocol, v3, df, split, sample = load_context()
    train_X = ncv.load_v3_train(protocol)["X"]
    Xall = df.set_index("id")[vd.feature_order()]
    sub = pd.read_csv(ROOT / "results" / "v3_prep" / "g1_subsample" / "subsample.csv")
    originals = [int(i) for i in sub["id"]]
    meta, cand_X = g4_candidates(df)
    out, timing = {}, {}
    for m in MODELS:
        r = frozen["models"].get(m, {})
        if r.get("status") == "infeasible" or r.get("thresholds", {}).get("deployed_tau") is None:
            out[m] = {"status": "no threshold"}
            continue
        cols = r["columns"]
        tr = Transform(pd.DataFrame({c: r["transform"]["fit_sorted"][c] for c in cols}))
        tau = r["thresholds"]["deployed_tau"]
        model, lime, codec, tex, kind = explainers(m, train_X)
        for g in ("A", "N"):
            require_screenable(codec, Xall.loc[parts["parts"][f"{m}|{g}"]["v"]["ids"]], f"{m}|{g}:v")
        require_screenable(codec, Xall.loc[originals[:5] if smoke else originals], f"{m}:originals")
        if m == "random_forest":
            require_screenable(codec, cand_X.loc[(meta.head(6) if smoke else meta)["candidate_uid"]], "g4 candidates")
        t0 = time.perf_counter()
        n_scr = 0
        res = {"deployed_tau": tau}
        for g in ("A", "N"):
            ids = parts["parts"][f"{m}|{g}"]["v"]["ids"]
            sc = screen(m, model, lime, codec, tex, kind, Xall.loc[ids])
            n_scr += len(sc)
            k = int((tr.T(sc[cols]) > tau).sum())
            res[f"V_{g}"] = {"n": len(ids), "flagged": k, "rate": round(k / len(ids), 5), "wilson95": wilson(k, len(ids)),
                             "clopper_pearson95": clopper_pearson(k, len(ids))}
        so = screen(m, model, lime, codec, tex, kind, Xall.loc[originals[:5] if smoke else originals])
        n_scr += len(so)
        res["original_27_flows"] = {"n": int(len(so)), "flagged": int((tr.T(so[cols]) > tau).sum())}
        if m == "random_forest":
            mm = meta.head(6) if smoke else meta
            sc = screen(m, model, lime, codec, tex, kind, cand_X.loc[mm["candidate_uid"]])
            n_scr += len(sc)
            flag = pd.Series(tr.T(sc[cols]) > tau, index=sc.index)
            for s in ("g4_rf_d14_confirmed", "g4_rf_d8_only"):
                part = mm[mm["set"] == s]
                f = flag.loc[part["candidate_uid"]]
                res[s] = {"candidates": int(len(part)), "flagged": int(f.sum()), "wilson95": wilson(int(f.sum()), int(len(part))),
                          "clopper_pearson95": clopper_pearson(int(f.sum()), int(len(part))),
                          "note": "descriptive: candidates cluster within flows" if s == "g4_rf_d14_confirmed" else "separate group; not successful attacks"}
                if s == "g4_rf_d14_confirmed":
                    by_flow = part.assign(flag=f.to_numpy()).groupby("sample_position")["flag"].all()
                    res[s]["flows_with_confirmed"] = int(len(by_flow))
                    res[s]["flows_with_an_unflagged_confirmed_candidate"] = int((~by_flow).sum())
                    k_res = int((~by_flow).sum())
                    res[s]["residual_success_rate_of_27"] = round(k_res / 27, 5)
                    res[s]["residual_wilson95"] = wilson(k_res, 27)
                    res[s]["residual_clopper_pearson95"] = clopper_pearson(k_res, 27)
                    res[s]["without_defense"] = {"flows": 12, "of": 27, "wilson95": wilson(12, 27)}
        sec = time.perf_counter() - t0
        timing[m] = {"screenings": n_scr, "seconds": round(sec, 1), "seconds_per_screening": round(sec / max(n_scr, 1), 3)}
        out[m] = res
    result = {"thresholds_sha256": (run / "thresholds.sha256").read_text(encoding="utf-8").strip(), "results": out,
              "timing": timing, "runner_sha256": RUNNER_SHA256,
              "not_screened": {"mlp_no_ttl39_d8_candidates": "separate model; needs its own calibration (decision I-6)",
                               "g1_near_misses": "not stored as feature vectors; not reconstructed (decision I-5)"},
              "statement": "Non-adaptive evaluation: candidates were found without knowledge of the screen. These results do not "
                           "establish robustness against an adaptive, threshold-aware attacker, and no candidate is physically valid at packet level.",
              "official_test_used": False, "smoke": smoke}
    write_json(run / "evaluation.json", result)
    print(json.dumps(result, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["draw", "calibrate", "evaluate"])
    ap.add_argument("--run")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run = SMOKE / datetime.now(timezone.utc).strftime("smoke_%Y%m%d_%H%M%S")
        run.mkdir(parents=True)
        t0 = time.perf_counter()
        phase_draw(run, smoke=True)
        phase_calibrate(run, alpha=0.2)
        phase_evaluate(run, smoke=True)
        print(json.dumps({"smoke_run": str(run), "elapsed_s": round(time.perf_counter() - t0, 1)}))
        return
    if a.phase == "draw":
        run = RUNS / datetime.now(timezone.utc).strftime("def2_%Y%m%d_%H%M%S")
        run.mkdir(parents=True)
        phase_draw(run, smoke=False)
        print(json.dumps({"run": str(run)}))
    elif a.phase == "calibrate":
        phase_calibrate(Path(a.run), alpha=ALPHA)
    elif a.phase == "evaluate":
        phase_evaluate(Path(a.run), smoke=False)
    else:
        ap.error("choose --phase or --smoke")


if __name__ == "__main__":
    main()
