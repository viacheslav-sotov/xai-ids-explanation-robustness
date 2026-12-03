"""Independent audit of the RQ5 analysis (docs/rq5_analysis_spec.md, section 9).

    python experiments/run_guarded.py experiments/unsw_rq5_audit.py results/v3_runs_rq5/<run>

Written separately from experiments/unsw_rq5_analysis.py and from src.unsw.v3_explain.rq5_matched:
  A1  input hashes against the E0 file manifest; analysis outputs against the analysis manifest
  A2  explanation cache: no key stored twice with different weights
  A3  candidate identity: the E0 lattice is rebuilt from the frozen sample; every summary candidate_uid must be
      reproduced (own implementation of the vector hash)
  A4  per-candidate RQ5 metrics recomputed from the cached LIME (seeds 22/33/44/55) and TreeSHAP weights with own
      ranking, Jaccard and Spearman code; must equal the stored rq5_* columns within 1e-9
  A5  flow-level values, medians and bootstrap intervals recomputed from the A4 values with own aggregation,
      median and percentile code; must equal rq5_results.json within 1e-9
The official test partition is never read (guard active); no explanation is computed.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.unsw import physical_repair as pr  # noqa: E402  (candidate lattice, frozen E0 definition)
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402  (LIME settings identifier only)
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

E0_RUN = ROOT / "results" / "v3_runs_e0" / "e0_budgetA_20261118_204015"
E0_MANIFEST = ROOT / "results" / "v3_runs_e0" / "analysis_budgetA" / "run_file_manifest.json"
PROTOCOL = ROOT / "experiments" / "step6_protocol_v3.json"
VARIANTS = {"random_forest_full42": ("random_forest", "full42", "probability"), "xgboost_full42": ("xgboost", "full42", "log_odds"),
            "random_forest_no_ttl39": ("random_forest", "no_ttl39", "probability"), "xgboost_no_ttl39": ("xgboost", "no_ttl39", "log_odds")}
SEEDS = (22, 33, 44, 55)
TOL_CAND, TOL_AGG = 1e-9, 1e-9


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def vec_hash(row: pd.Series, feats: list[str]) -> str:
    parts = []
    for f in feats:
        v = row[f]
        parts.append(v if isinstance(v, str) else repr(float(v)))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def ckey(expl, model_sha, fs, settings, seed, vec) -> str:
    return hashlib.sha256(json.dumps([expl, model_sha, fs, settings, seed, vec]).encode()).hexdigest()


# ---------- own metric implementations ----------
def order(w: dict) -> list[str]:
    return [f for _, f in sorted((-abs(v), f) for f, v in w.items())]


def avg_ranks(vals: list[float]) -> list[float]:
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            r[idx[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    return float("nan") if saa == 0 or sbb == 0 else sab / math.sqrt(saa * sbb)


def metrics(a: dict, b: dict) -> dict:
    oa, ob = order(a), order(b)
    n = len(oa)
    ra = {f: i for i, f in enumerate(oa)}
    rb = {f: i for i, f in enumerate(ob)}
    d2 = sum((ra[f] - rb[f]) ** 2 for f in oa)
    feats = sorted(a)
    tie = pearson(avg_ranks([abs(a[f]) for f in feats]), avg_ranks([abs(b[f]) for f in feats]))
    return {"top10_jaccard": len(set(oa[:10]) & set(ob[:10])) / len(set(oa[:10]) | set(ob[:10])),
            "spearman_rho": 1 - 6 * d2 / (n * (n * n - 1)),
            "spearman_abs_tieaware": tie, "top1_agreement": float(oa[0] == ob[0])}


# ---------- own aggregation ----------
def med(x: list[float]) -> float:
    x = sorted(v for v in x if v == v)
    n = len(x)
    return x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2


def pct(x: np.ndarray, q: float) -> float:
    s = np.sort(x)
    pos = (len(s) - 1) * q / 100
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def main() -> None:
    run = Path(sys.argv[1])
    report = {"run": run.name, "checks": {}}
    man = json.loads(E0_MANIFEST.read_text(encoding="utf-8-sig"))[E0_RUN.name]
    a1 = all(sha(E0_RUN / f) == man[f]["sha256"] for v in VARIANTS for f in (f"summary_{v}.csv", f"noise_bands_{v}.csv"))
    a1 = a1 and sha(E0_RUN / "explanations_cache.jsonl") == man["explanations_cache.jsonl"]["sha256"]
    amn = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    a1 = a1 and all(sha(run / n) == h for n, h in amn["outputs_sha256"].items())
    report["checks"]["A1_hashes"] = bool(a1)

    # A2 cache
    entries, conflicts = {}, 0
    with open(E0_RUN / "explanations_cache.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["variant"] not in VARIANTS:
                continue
            if r["key"] in entries and entries[r["key"]] != r["weights"]:
                conflicts += 1
            entries[r["key"]] = r["weights"]
    report["checks"]["A2_cache_conflicts"] = conflicts

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    sample = vs.load_frozen_sample(protocol)
    X = vd.load_official_train().set_index("id").loc[sample["id"], vd.feature_order()]
    allf = vd.feature_order()
    lattice = {}
    for fid in sample["id"]:
        for _, cand, _ in pr.valid_lattice_candidates(X.loc[fid], "A"):
            lattice[f"{int(fid)}:{vec_hash(cand, allf)[:16]}"] = (int(fid), cand)

    res = json.loads((run / "rq5_results.json").read_text(encoding="utf-8"))
    a3_missing, a4_max, a4_bad, a4_n = 0, 0.0, 0, 0
    a5_max, a5_bad = 0.0, 0
    for v, (mk, fs, kind) in VARIANTS.items():
        m = fm.load_final_model(mk, fs)
        feats = list(m.features)
        st = vx.settings_hash(vx.lime_settings(len(feats)))
        summ = pd.read_csv(E0_RUN / f"summary_{v}.csv")
        summ = summ[summ["rq5_n_features"].notna()]
        rec = []
        for _, s in summ.iterrows():
            if s["candidate_uid"] not in lattice:
                a3_missing += 1
                continue
            fid, cand = lattice[s["candidate_uid"]]
            orig = X.loc[fid]
            vo, vc = vec_hash(orig, feats), vec_hash(cand, feats)
            so = entries[ckey("treeshap", m.sha256, m.feature_set, kind, None, vo)]
            sc = entries[ckey("treeshap", m.sha256, m.feature_set, kind, None, vc)]
            per = [metrics(entries[ckey("lime", m.sha256, m.feature_set, st, sd, vo)],
                           entries[ckey("lime", m.sha256, m.feature_set, st, sd, vc)]) for sd in SEEDS]
            lime = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
            sh = metrics(so, sc)
            got = {"rq5_lime_top10_jaccard": lime["top10_jaccard"], "rq5_shap_top10_jaccard": sh["top10_jaccard"],
                   "rq5_lime_spearman_rho": lime["spearman_rho"], "rq5_shap_spearman_rho": sh["spearman_rho"],
                   "rq5_lime_spearman_abs_tieaware": lime["spearman_abs_tieaware"], "rq5_shap_spearman_abs_tieaware": sh["spearman_abs_tieaware"],
                   "rq5_lime_top1_changed": 1 - lime["top1_agreement"], "rq5_shap_top1_changed": 1 - sh["top1_agreement"]}
            for c, val in got.items():
                ref = s[c]
                if (ref != ref) and (val != val):
                    continue
                dlt = abs(float(ref) - val)
                a4_max = max(a4_max, dlt)
                a4_bad += dlt > TOL_CAND
            a4_n += 1
            rec.append({"flow": fid, "reliable": bool(s["shap_pair_reliable"]), **got})
        df = pd.DataFrame(rec)
        df = df[df["reliable"]]
        prim = res["variants"][v]["primary"]
        flows = sorted(df["flow"].unique())
        grp = defaultdict(list)
        for r in df.to_dict("records"):
            grp[r["flow"]].append(r)
        n = len(flows)
        idx = np.random.default_rng(2026).integers(0, n, size=(10000, n))
        for met, (lc, sc) in {"top10_jaccard": ("rq5_lime_top10_jaccard", "rq5_shap_top10_jaccard"),
                              "spearman_rho": ("rq5_lime_spearman_rho", "rq5_shap_spearman_rho"),
                              "spearman_abs_tieaware": ("rq5_lime_spearman_abs_tieaware", "rq5_shap_spearman_abs_tieaware"),
                              "top1_changed": ("rq5_lime_top1_changed", "rq5_shap_top1_changed")}.items():
            vals = {"lime": [], "shap": [], "diff": []}
            for fl in flows:
                rows = grp[fl]
                for part, fn in (("lime", lambda r: r[lc]), ("shap", lambda r: r[sc]), ("diff", lambda r: r[lc] - r[sc])):
                    xs = [fn(r) for r in rows if fn(r) == fn(r)]
                    vals[part].append(sum(xs) / len(xs) if xs else float("nan"))
            for part in ("lime", "shap", "diff"):
                arr = np.array(vals[part])
                checks = [(med(list(arr)), prim[met][f"{part}_median"])]
                boot = np.array([med(list(arr[row])) for row in idx])
                checks += [(pct(boot, 2.5), prim[met][f"{part}_ci95"][0]), (pct(boot, 97.5), prim[met][f"{part}_ci95"][1])]
                for a, b in checks:
                    a5_max = max(a5_max, abs(a - b))
                    a5_bad += abs(a - b) > TOL_AGG
        report.setdefault("candidates_checked", {})[v] = int(len(rec))
    report["checks"].update({"A3_candidate_uids_not_reproduced": a3_missing, "A4_values_over_tol": int(a4_bad),
                             "A4_max_abs_diff": a4_max, "A4_candidates": a4_n, "A5_values_over_tol": int(a5_bad), "A5_max_abs_diff": a5_max})
    report["ok"] = bool(a1 and conflicts == 0 and a3_missing == 0 and a4_bad == 0 and a5_bad == 0)
    (run / "audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
