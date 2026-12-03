"""P2: chronological, detection-only robustness study (docs/validation_protocols_v1.md, P2 + correction C-P2).

    python experiments/run_guarded.py experiments/unsw_p2_chrono.py build      # mapping check, cut, samples, frozen manifest
    python experiments/run_guarded.py experiments/unsw_p2_chrono.py fit --run <dir>   # only with a frozen manifest

A SEPARATE within-capture temporal study. Its source, the raw files UNSW-NB15_1..4.csv, contains the records of both
official partitions, including the official test records; the official test FILE is never opened (guard active).
The models are refits of the eight frozen configurations, not the pinned P1 models.

Frozen rules implemented here (C-P2 numbering):
  mapping   WS1b renames; categories stripped (Backdoors -> Backdoor; empty -> Normal); blank ct_flw_http_mthd,
            is_ftp_login, ct_ftp_cmd -> 0; rate = (spkts + dpkts - 1) / dur (0 if dur = 0); dtypes cast to the official
            training partition's dtypes (stop if a value is not exactly representable).
  check     on the training-partition rows that link to exactly one raw record (WS1b link key), every one of the 42
            mapped features must agree on >= 99.9% of rows, else STOP before any sampling. Agreement rule, fixed
            before the check: categorical values equal as stripped strings; numeric values numpy.isclose(rtol=1e-6,
            atol=1e-6). Exact-equality shares are reported as well.
  1  Feb 18 = records after the largest Stime gap (WS1b period 2).
  2  label-conflicting duplicate groups (identical 42-feature vector, both labels) removed.
  3  t_c = start + 0.8 (end - start), start = min Stime, end = max Ltime of the Feb 18 records; E: Stime < t_c, L: rest.
  4  L records whose vector occurs in E removed.
  5  n_E = 140,272 (44,800 normal / 95,472 attack), n_L = 35,069 (11,200 / 23,869); attack categories allocated by
     largest remainder in proportion to the block's eligible attack mix (ties: category name).
  6  feasibility: if a block lacks rows, n_L = largest size keeping the normal share, n_E = 4 n_L (recorded).
  7  T sample: default_rng(8201), without replacement, E then L, normal then categories in name order.
  8  R: groups (identical vectors) of T_train u T_test; per label (normal, then attack) groups shuffled with
     default_rng(8202), added whole while <= the label's T_train count, then the next group cut with default_rng(8203)
     to fill exactly (its other rows discarded); R_test = all remaining whole groups subsampled with default_rng(8204)
     to T_test's label counts (all rows if fewer; shortfall reported).
  9  selection manifest written and hashed; `fit` refuses to run without it.
Models: sklearn.base.clone of each pinned model's pipeline (identical hyperparameters and random_state), refitted on
T_train and R_train; threshold 0.5. Endpoints: the P1 metric set with Wilson intervals; percentile bootstrap
(2,000 resamples, default_rng(8203), T_test and R_test resampled independently in each iteration) for F1, ROC-AUC,
PR-AUC and the T - R differences in F1, recall and FPR; recall per category on both test sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
RAW_FILES = [RAW / f"UNSW-NB15_{i}.csv" for i in range(1, 5)]
FEATURES_FILE = RAW / "NUSW-NB15_features.csv"
OUT_ROOT = ROOT / "results" / "v3_validation" / "p2_chrono"
RENAME = {"Spkts": "spkts", "Dpkts": "dpkts", "Sload": "sload", "Dload": "dload", "Sjit": "sjit", "Djit": "djit",
          "Sintpkt": "sinpkt", "Dintpkt": "dinpkt", "smeansz": "smean", "dmeansz": "dmean", "res_bdy_len": "response_body_len",
          "ct_src_ ltm": "ct_src_ltm", "ct_src_ltm": "ct_src_ltm", "Label": "label"}
BLANK_FILLED = ("ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd")
LINK_KEY = ["proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss", "swin", "dwin",
            "stcpb", "dtcpb", "smean", "dmean", "trans_depth", "response_body_len", "dur6"]
CATEGORICAL = ("proto", "service", "state")
MAPPING_THRESHOLD = 0.999
N_E, N_L = 140_272, 35_069
NORMAL_SHARE = (56_000, 175_341)
SEED_T, SEED_R_SHUFFLE, SEED_R_PART, SEED_R_TEST, SEED_BOOT = 8201, 8202, 8203, 8204, 8203
N_BOOT = 2000
MODELS = ("random_forest", "xgboost", "mlp", "logistic_regression")
FEATURE_SETS = ("full42", "no_ttl39")
RUNNER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class P2Stop(SystemExit):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> str:
    text = json.dumps(obj, indent=1, default=str)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_cat(s: pd.Series) -> pd.Series:
    s = s.fillna("Normal").astype(str).str.strip()
    return s.replace({"": "Normal", "nan": "Normal", "Backdoors": "Backdoor"})


def n_normal(n: int) -> int:
    return int(round(n * NORMAL_SHARE[0] / NORMAL_SHARE[1]))


def allocate(n: int, counts: dict) -> dict:
    total = sum(counts.values())
    exact = {c: n * counts[c] / total for c in counts}
    k = {c: int(np.floor(exact[c])) for c in counts}
    for c in sorted(counts, key=lambda c: (-(exact[c] - k[c]), c))[: n - sum(k.values())]:
        k[c] += 1
    return k


def r_select(pool: pd.DataFrame, t_train_labels: np.ndarray, t_test_labels: np.ndarray):
    """Condition R (C-P2 step 8). pool: rows indexed by rid with columns label and key (vector hash)."""
    rs, rp, rt = np.random.default_rng(SEED_R_SHUFFLE), np.random.default_rng(SEED_R_PART), np.random.default_rng(SEED_R_TEST)
    r_train, r_rest, discarded = [], [], 0
    for lab in (0, 1):
        sub = pool[pool["label"] == lab]
        target = int((t_train_labels == lab).sum())
        groups = sub.groupby("key").groups
        ordered = sorted(groups)                          # exact uint64 keys (no float conversion)
        keys = [ordered[j] for j in rs.permutation(len(ordered))]
        n, i = 0, -1
        for i, k in enumerate(keys):
            members = sorted(int(x) for x in groups[k])
            if n + len(members) <= target:
                r_train += members
                n += len(members)
                if n == target:
                    break
            else:
                take = sorted(int(x) for x in rp.choice(members, size=target - n, replace=False))
                r_train += take
                discarded += len(members) - len(take)
                n = target
                break
        if n != target:
            raise P2Stop(f"R_train cannot reach {target} rows of label {lab}")
        r_rest += [int(x) for kk in keys[i + 1:] for x in groups[kk]]
    rest = pool.loc[sorted(r_rest)]
    r_test, shortfall = [], {}
    for lab in (0, 1):
        need = int((t_test_labels == lab).sum())
        cand = np.sort(rest.index[rest["label"] == lab].to_numpy())
        shortfall[lab] = max(0, need - len(cand))
        r_test += [int(x) for x in (rt.choice(cand, size=need, replace=False) if len(cand) >= need else cand)]
    return sorted(r_train), sorted(r_test), discarded, shortfall


# ------------------------------------------------------------------------------------------------ data
def load_raw(train_dtypes: pd.Series, feats: list) -> pd.DataFrame:
    names = [n.strip() if n != "ct_src_ ltm" else n for n in pd.read_csv(FEATURES_FILE, encoding="latin-1")["Name"]]
    frames = []
    for i, path in enumerate(RAW_FILES, 1):
        df = pd.read_csv(path, header=None, names=names, low_memory=False,
                         usecols=[n for n in names if n not in ("srcip", "sport", "dstip", "dsport")])
        df["raw_file"] = i
        df["raw_row"] = np.arange(len(df))
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True).rename(columns=RENAME)
    raw["rid"] = raw["raw_file"].astype(np.int64) * 10_000_000 + raw["raw_row"].astype(np.int64)
    raw["attack_cat"] = clean_cat(raw["attack_cat"])
    for c in BLANK_FILLED:
        raw[c] = pd.to_numeric(raw[c].astype(str).str.strip().replace({"": "0", "nan": "0"}), errors="raise").fillna(0)
    raw["rate"] = np.where(raw["dur"] > 0, (raw["spkts"] + raw["dpkts"] - 1) / raw["dur"].where(raw["dur"] > 0, 1), 0.0)
    for c in CATEGORICAL:
        raw[c] = raw[c].astype(str).str.strip()
    for c in feats:
        want = train_dtypes[c]
        if raw[c].dtype != want:
            conv = raw[c].astype(want)
            if c not in CATEGORICAL and not np.array_equal(conv.astype("float64").to_numpy(), raw[c].astype("float64").to_numpy()):
                raise P2Stop(f"raw column {c} is not exactly representable as {want}")
            raw[c] = conv
    raw["label"] = raw["label"].astype(int)
    return raw


def feature_key(df: pd.DataFrame, feats: list) -> np.ndarray:
    return pd.util.hash_pandas_object(df[feats], index=False).to_numpy()


def mapping_check(raw: pd.DataFrame, part: pd.DataFrame, feats: list) -> dict:
    def keyed(df):
        k = pd.DataFrame({c: df[c] for c in LINK_KEY if c != "dur6"})
        k["dur6"] = df["dur"].astype("float64").round(6)
        for c in LINK_KEY:
            k[c] = k[c].astype(str).str.strip() if c in CATEGORICAL else pd.to_numeric(k[c], errors="coerce").astype("float64")
        return pd.util.hash_pandas_object(k[LINK_KEY], index=False).to_numpy()
    rk, pk = keyed(raw), keyed(part)
    counts = pd.Series(rk).value_counts()
    nmatch = pd.Series(pk).map(counts).fillna(0).astype(int).to_numpy()
    first = pd.DataFrame({"k": rk, "pos": np.arange(len(raw))}).drop_duplicates("k").set_index("k")["pos"]
    uniq = np.where(nmatch == 1)[0]
    rpos = first.loc[pk[uniq]].to_numpy()
    P, R = part.iloc[uniq].reset_index(drop=True), raw.iloc[rpos].reset_index(drop=True)
    res = {}
    for c in feats + ["label", "attack_cat"]:
        if c in CATEGORICAL or c == "attack_cat":
            ok = P[c].astype(str).str.strip().to_numpy() == R[c].astype(str).to_numpy()
            exact = ok
        else:
            a, b = P[c].astype("float64").to_numpy(), R[c].astype("float64").to_numpy()
            ok = np.isclose(a, b, rtol=1e-6, atol=1e-6)
            exact = a == b
        res[c] = {"agree": round(float(ok.mean()), 6), "exact": round(float(exact.mean()), 6), "disagree_rows": int((~ok).sum())}
    failing = {c: v for c, v in res.items() if v["agree"] < MAPPING_THRESHOLD}
    return {"linked_rows": int(len(uniq)), "ws1b_linked_rows": 75_087, "rule": "categorical equal; numeric isclose(rtol=1e-6, atol=1e-6)",
            "threshold": MAPPING_THRESHOLD, "per_feature": res, "failing": sorted(failing), "passed": not failing}


def build(run: Path) -> dict:
    from src.unsw import v3_data as vd
    feats = vd.feature_order()
    part = vd.load_official_train()
    raw = load_raw(part[feats].dtypes, feats)
    hashes = {p.name: sha256_file(p) for p in RAW_FILES + [FEATURES_FILE]}
    mc = mapping_check(raw, part, feats)
    out = {"created_utc": datetime.now(timezone.utc).isoformat(), "runner_sha256": RUNNER_SHA256, "raw_sha256": hashes,
           "raw_rows": int(len(raw)), "mapping_check": mc, "official_test_file_opened": False}
    if not mc["passed"]:
        out["status"] = "STOPPED: mapping check failed before any sampling"
        write_json(run / "build_stopped.json", out)
        raise P2Stop(f"mapping check failed for {mc['failing']}; see {run / 'build_stopped.json'}")
    # 1. Feb 18
    st = np.sort(raw["Stime"].unique())
    gaps = np.diff(st)
    cut_period = st[np.argmax(gaps)] + gaps[np.argmax(gaps)] / 2
    feb = raw[raw["Stime"] >= cut_period].copy()
    # 2. label conflicts
    feb["key"] = feature_key(feb, feats)
    conflict = feb.groupby("key")["label"].transform("nunique").to_numpy() > 1
    removed_conflict = int(conflict.sum())
    feb = feb[~conflict]
    # 3. cut
    start, end = float(feb["Stime"].min()), float(feb["Ltime"].max())
    t_c = start + 0.8 * (end - start)
    E, L = feb[feb["Stime"] < t_c], feb[feb["Stime"] >= t_c]
    # 4. cross-cut duplicates
    inE = L["key"].isin(set(E["key"]))
    removed_cross = int(inE.sum())
    L = L[~inE]
    # 5./6. sizes and feasibility
    sizes = {"E": [n_normal(N_E), N_E - n_normal(N_E)], "L": [n_normal(N_L), N_L - n_normal(N_L)]}
    avail = {b: [int((d["label"] == 0).sum()), int((d["label"] == 1).sum())] for b, d in (("E", E), ("L", L))}
    feasibility = {"targets": sizes, "available": avail, "reduced": False}
    if any(avail[b][i] < sizes[b][i] for b in sizes for i in (0, 1)):
        n_l = N_L
        while n_l > 0 and not (avail["L"][0] >= n_normal(n_l) and avail["L"][1] >= n_l - n_normal(n_l)
                               and avail["E"][0] >= n_normal(4 * n_l) and avail["E"][1] >= 4 * n_l - n_normal(4 * n_l)):
            n_l -= 1
        sizes = {"E": [n_normal(4 * n_l), 4 * n_l - n_normal(4 * n_l)], "L": [n_normal(n_l), n_l - n_normal(n_l)]}
        feasibility.update({"reduced": True, "targets_after": sizes})
    # 7. T sample
    rng = np.random.default_rng(SEED_T)
    pick, alloc = {}, {}
    for b, d in (("E", E), ("L", L)):
        ids = list(rng.choice(np.sort(d.loc[d["label"] == 0, "rid"].to_numpy()), size=sizes[b][0], replace=False))
        att = d[d["label"] == 1]
        alloc[b] = allocate(sizes[b][1], att["attack_cat"].value_counts().to_dict())
        for c in sorted(alloc[b]):
            if alloc[b][c]:
                ids += list(rng.choice(np.sort(att.loc[att["attack_cat"] == c, "rid"].to_numpy()), size=alloc[b][c], replace=False))
        pick[b] = sorted(int(i) for i in ids)
    T_train, T_test = feb.set_index("rid").loc[pick["E"]], feb.set_index("rid").loc[pick["L"]]
    # 8. R
    pool = pd.concat([T_train, T_test])
    r_train, r_test, discarded, shortfall = r_select(pool, T_train["label"].to_numpy(), T_test["label"].to_numpy())
    sets = {"T_train": pick["E"], "T_test": pick["L"], "R_train": sorted(r_train), "R_test": sorted(r_test)}
    desc = {}
    for name, ids in sets.items():
        d = feb.set_index("rid").loc[ids]
        desc[name] = {"rows": len(ids), "normal": int((d["label"] == 0).sum()), "attack": int((d["label"] == 1).sum()),
                      "categories": {k: int(v) for k, v in d["attack_cat"].value_counts().sort_index().items()},
                      "stime_range": [float(d["Stime"].min()), float(d["Stime"].max())]}
    out.update({
        "status": "frozen", "feb18_records": int((raw["Stime"] >= cut_period).sum()), "period_cut": float(cut_period),
        "label_conflict_rows_removed": removed_conflict, "span": [start, end], "t_c": t_c,
        "t_c_utc": datetime.fromtimestamp(t_c, tz=timezone.utc).isoformat(),
        "eligible": {"E": avail["E"], "L": avail["L"]}, "cross_cut_duplicates_removed_from_L": removed_cross,
        "row_share_of_E_among_eligible": round(len(E) / (len(E) + len(L)), 4), "feasibility": feasibility,
        "allocation": alloc, "R": {"discarded_rows": discarded, "test_shortfall_by_label": shortfall},
        "sets": desc, "seeds": {"T": SEED_T, "R_shuffle": SEED_R_SHUFFLE, "R_part": SEED_R_PART, "R_test": SEED_R_TEST}})
    sel = run / "selection.json"
    sh = write_json(sel, {"sets": sets})
    out["selection_sha256"] = sh
    mh = write_json(run / "build_manifest.json", out)
    (run / "build_manifest.sha256").write_text(mh + "\n", encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ fit
def fit(run: Path, n_boot: int = N_BOOT) -> dict:
    from sklearn.base import clone
    from experiments import unsw_v3_official_test as ot
    from src.unsw import v3_data as vd
    from src.unsw import v3_final_models as fm
    text = (run / "build_manifest.json").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != (run / "build_manifest.sha256").read_text(encoding="utf-8").strip():
        raise P2Stop("build manifest changed after freezing")
    man = json.loads(text)
    if man.get("status") != "frozen" or man["runner_sha256"] != RUNNER_SHA256:
        raise P2Stop("no frozen selection from this runner")
    stext = (run / "selection.json").read_text(encoding="utf-8")
    if hashlib.sha256(stext.encode("utf-8")).hexdigest() != man["selection_sha256"]:
        raise P2Stop("selection.json changed after freezing")
    sets = json.loads(stext)["sets"]
    feats = vd.feature_order()
    part = vd.load_official_train()
    raw = load_raw(part[feats].dtypes, feats)
    if {p.name: sha256_file(p) for p in RAW_FILES + [FEATURES_FILE]} != man["raw_sha256"]:
        raise P2Stop("raw files changed since the build")
    R = raw.set_index("rid")
    data = {k: R.loc[v] for k, v in sets.items()}
    res, rows, configs, timing = {}, {}, {}, {}
    probas = {"T": {}, "R": {}}
    for m in MODELS:
        for fs in FEATURE_SETS:
            pinned = fm.load_final_model(m, fs)
            configs[f"{m}|{fs}"] = {"pinned_sha256": pinned.sha256,
                                    "params_sha256": hashlib.sha256(json.dumps(pinned.pipeline.get_params(deep=True), sort_keys=True,
                                                                               default=str).encode()).hexdigest()}
            for cond in ("T", "R"):
                tr, te = data[f"{cond}_train"], data[f"{cond}_test"]
                est = clone(pinned.pipeline)
                t0 = time.perf_counter()
                est.fit(tr[feats], tr["label"].to_numpy())
                timing[f"{m}|{fs}|{cond}"] = round(time.perf_counter() - t0, 1)
                p = est.predict_proba(te[feats])[:, 1]
                probas[cond][f"{m}|{fs}"] = p
    ys = {c: data[f"{c}_test"]["label"].to_numpy() for c in ("T", "R")}
    cats = {c: data[f"{c}_test"]["attack_cat"].to_numpy() for c in ("T", "R")}
    for c in ("T", "R"):
        res[c] = {}
        for k, p in probas[c].items():
            e = ot.point_endpoints(ys[c], p, fm.DECISION_THRESHOLD)
            pred = (p >= fm.DECISION_THRESHOLD).astype(int)
            e["recall_by_category"] = {}
            for cat in sorted(set(cats[c]) - {"Normal"}):
                mask = (cats[c] == cat) & (ys[c] == 1)
                kk = int(pred[mask].sum())
                e["recall_by_category"][cat] = {"n": int(mask.sum()), "detected": kk, "recall": round(kk / mask.sum(), 6) if mask.sum() else None,
                                                "wilson95": ot.wilson(kk, int(mask.sum()))}
            res[c][k] = e
        rows[c] = pd.DataFrame({"rid": data[f"{c}_test"].index.to_numpy(), "label": ys[c], "attack_cat": cats[c],
                                **{f"p__{k}": v for k, v in probas[c].items()}})
    boot = bootstrap_tr(ys, probas, fm.DECISION_THRESHOLD, n_boot)
    for c in ("T", "R"):
        for k in res[c]:
            res[c][k]["bootstrap95"] = boot["per_condition"][c][k]
    diff = {k: {m: {"point": round(res["T"][k][m] - res["R"][k][m], 6), "ci95": boot["t_minus_r"][k][m]} for m in ("f1", "recall", "fpr")}
            for k in res["T"]}
    rl = run / "rowlevel"
    rl.mkdir(exist_ok=True)
    rh = {}
    for c in ("T", "R"):
        p = rl / f"predictions_{c}.csv.gz"
        rows[c].to_csv(p, index=False)
        rh[p.name] = sha256_file(p)
    metrics = {"conditions": res, "t_minus_r": diff, "bootstrap": {"n_boot": n_boot, "seed": SEED_BOOT,
               "method": "T_test and R_test resampled independently per iteration; percentile 2.5/97.5"},
               "threshold": fm.DECISION_THRESHOLD, "label": "separate within-capture temporal study; refitted configurations, not the pinned P1 models"}
    mh = write_json(run / "metrics.json", metrics)
    write_json(run / "fit_manifest.json", {"runner_sha256": RUNNER_SHA256, "build_manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                           "metrics_sha256": mh, "rowlevel_sha256": rh, "configs": configs, "fit_seconds": timing,
                                           "official_test_file_opened": False})
    return metrics


def bootstrap_tr(ys: dict, probas: dict, threshold: float, n_boot: int) -> dict:
    from experiments import unsw_v3_official_test as ot
    rng = np.random.default_rng(SEED_BOOT)
    keys = list(probas["T"])
    grp = {c: {k: ot.score_groups(probas[c][k]) for k in keys} for c in ("T", "R")}
    pred = {c: {k: (probas[c][k] >= threshold).astype(int) for k in keys} for c in ("T", "R")}
    st = {c: {k: {m: [] for m in ("f1", "recall", "fpr", "roc_auc", "pr_auc")} for k in keys} for c in ("T", "R")}
    for _ in range(n_boot):
        for c in ("T", "R"):
            n = len(ys[c])
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            for k in keys:
                r = ot.rates(ot.confusion(ys[c], pred[c][k], w))
                auc, ap = ot.weighted_auc_ap(grp[c][k][1], len(grp[c][k][0]), ys[c], w)
                s = st[c][k]
                s["f1"].append(r["f1"]); s["recall"].append(r["recall"]); s["fpr"].append(r["fpr"]); s["roc_auc"].append(auc); s["pr_auc"].append(ap)
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)]
    return {"per_condition": {c: {k: {m: ci(st[c][k][m]) for m in ("f1", "roc_auc", "pr_auc")} for k in keys} for c in ("T", "R")},
            "t_minus_r": {k: {m: ci(np.array(st["T"][k][m]) - np.array(st["R"][k][m])) for m in ("f1", "recall", "fpr")} for k in keys}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "fit"])
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.phase == "build":
        run = OUT_ROOT / datetime.now(timezone.utc).strftime("p2_%Y%m%d_%H%M%S")
        run.mkdir(parents=True)
        out = build(run)
        print(json.dumps({k: out[k] for k in ("t_c_utc", "eligible", "cross_cut_duplicates_removed_from_L", "feasibility", "sets", "R")}, indent=1))
        print(json.dumps({"run": str(run)}))
    else:
        fit(Path(a.run))
        print(json.dumps({"fitted": a.run}))


if __name__ == "__main__":
    main()
