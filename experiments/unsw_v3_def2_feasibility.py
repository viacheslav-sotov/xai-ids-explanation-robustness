"""DEF-2 preparation: CP-2 feasibility counts and the DD-10 timing benchmark. No screening score is computed.

    python experiments/run_guarded.py experiments/unsw_v3_def2_feasibility.py            # counts
    python experiments/run_guarded.py experiments/unsw_v3_def2_feasibility.py --benchmark

Counts (CP-2, docs/defense_calibration_cp2_cp3_rev.md, section 1): for the pinned full42 RF, XGBoost and MLP, the
clean validation-side flows that produce an alert (P(Attack) >= 0.5), split into attack alerts (A) and
false-positive normal alerts (N), minus the exclusion set X (frozen 263-flow sample, the v2 pilot flows,
flow 74771, and every flow sharing a 42-feature vector with them). Pools are deduplicated by feature-vector group.
Only counts, compositions, overlaps and hashes of id lists are written; no flow is drawn into C_fit/C_cal/V.

Benchmark (DD-10): wall time of single LIME calls, of a five-call mean explanation, of TreeSHAP, and of one DEF-2
screening (4 LIME + 1 TreeSHAP), on 30 flows of the frozen attack sample (not on the calibration pool).
Explanations are discarded; only timings and peak memory are written.
Output: results/v3_prep/def2_feasibility/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_v3_attack_sample as smp  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

OUT = ROOT / "results" / "v3_prep" / "def2_feasibility"
MODELS = ("random_forest", "xgboost", "mlp")
TREES = ("random_forest", "xgboost")
TRANSFER_FLOW = 74771
PROTOCOL_V3 = ROOT / "experiments" / "step6_protocol_v3.json"
TIERS = [("full", 499, (100, 199, 200)), ("reduced", 299, (50, 149, 100)), ("minimum", 180, None)]
SCREEN_SEEDS = (501, 502, 503, 504)
BENCH_FLOWS = 30


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def tier(m: int) -> dict:
    for name, need, sizes in TIERS:
        if m >= need:
            if sizes is None:
                fit = m // 5
                cal = 2 * m // 5
                sizes = (fit, cal, m - fit - cal)
            return {"tier": name, "c_fit": sizes[0], "c_cal": sizes[1], "v": sizes[2]}
    return {"tier": "infeasible", "c_fit": 0, "c_cal": 0, "v": 0}


def ids_sha(ids) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in sorted(ids)).encode()).hexdigest()


def dedupe(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("id").drop_duplicates("group_id", keep="first")


def counts() -> dict:
    protocol = ncv.load_protocol()
    df = vd.load_official_train()
    s = protocol["data"]["split"]
    split = vd.disjoint_split(df, s["validation_fraction"], s["seed"], label_conflicts=protocol["data"]["label_conflict_rule"])
    info = split["info"]
    val = info.iloc[np.sort(split["validation"])].copy()
    train_hashes = set(info["hash"].to_numpy()[split["train"]])
    X = df.iloc[val["row"].to_numpy()][vd.feature_order()]
    val["is_tcp"] = (df.iloc[val["row"].to_numpy()]["proto"] == "tcp").to_numpy()

    v3 = json.loads(PROTOCOL_V3.read_text(encoding="utf-8"))
    sample = vs.load_frozen_sample(v3)
    pilot = set(v3["attack_sample"]["excluded_v2_pilot_official_ids"])
    x_ids = set(sample["id"].astype(int)) | pilot | {TRANSFER_FLOW}
    x_groups = set(info.loc[info["id"].isin(x_ids), "group_id"])
    val["in_X"] = val["id"].isin(x_ids) | val["group_id"].isin(x_groups)

    out = {"split_digest": vd.split_digest(split), "validation_rows": int(len(val)),
           "validation_attack": int((val["label"] == 1).sum()), "validation_normal": int((val["label"] == 0).sum()),
           "exclusion_set": {"official_ids": len(x_ids), "frozen_sample": int(len(sample)), "pilot_ids": len(pilot),
                             "transfer_flow_in_pilot": TRANSFER_FLOW in pilot, "groups": len(x_groups),
                             "validation_rows_excluded": int(val["in_X"].sum())},
           "models": {}}
    pools = {}
    for m in MODELS:
        model = fm.load_final_model(m, "full42")
        alert = model.predict_attack_proba(X) >= fm.DECISION_THRESHOLD
        v = val.assign(alert=alert)
        res = {"model_sha256": model.sha256, "alerts": int(alert.sum())}
        for g, lab in (("A", 1), ("N", 0)):
            rows = v[v["alert"] & (v["label"] == lab)]
            pool_rows = rows[~rows["in_X"]]
            pool = dedupe(pool_rows)
            pools[(m, g)] = set(pool["id"].astype(int))
            sizes = pool_rows.groupby("group_id").size()
            r = {"alert_rows": int(len(rows)), "rows_after_exclusion": int(len(pool_rows)),
                 "excluded_by_X": int(rows["in_X"].sum()), "distinct_vectors": int(len(pool)),
                 "rows_in_duplicate_groups": int(sizes[sizes > 1].sum()), "duplicate_groups": int((sizes > 1).sum()),
                 "largest_group": int(sizes.max()) if len(sizes) else 0,
                 "tcp": int(pool["is_tcp"].sum()), "other": int((~pool["is_tcp"]).sum()),
                 "shared_with_train_side": int(pool["hash"].isin(train_hashes).sum()),
                 "ids_sha256": ids_sha(pool["id"])}
            if g == "A":
                r["by_category"] = {str(k): int(n) for k, n in pool["attack_cat"].value_counts().sort_index().items()}
            r.update(tier(len(pool)))
            res[g] = r
        n_rows = res["N"]["alert_rows"]
        a_rows = res["A"]["alert_rows"]
        res["normal_share_of_alerts_rows"] = round(n_rows / (n_rows + a_rows), 5)
        res["normal_share_wilson95"] = wilson(n_rows, n_rows + a_rows)
        order = ["full", "reduced", "minimum", "infeasible"]
        res["model_tier"] = max(res["A"]["tier"], res["N"]["tier"], key=order.index)
        res["A_N_vector_overlap"] = len(set(v.loc[v["alert"] & (v["label"] == 1), "group_id"]) &
                                        set(v.loc[v["alert"] & (v["label"] == 0), "group_id"]))
        out["models"][m] = res
    out["pool_overlap_between_models"] = {f"{a}|{b}|{g}": len(pools[(a, g)] & pools[(b, g)])
                                          for g in ("A", "N") for i, a in enumerate(MODELS) for b in MODELS[i + 1:]}
    out["official_test_used"] = False
    out["scores_computed"] = 0
    return out


def peak_rss_mb():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 2 ** 20, 1)
    except Exception:
        return None


def benchmark() -> dict:
    protocol = ncv.load_protocol()
    train = ncv.load_v3_train(protocol)
    df = vd.load_official_train()
    sample = vs.load_frozen_sample(json.loads(PROTOCOL_V3.read_text(encoding="utf-8")))
    flows = sorted(int(i) for i in sample["id"])[:BENCH_FLOWS]
    X = df.set_index("id").loc[flows, vd.feature_order()]
    res = {"flows": flows, "lime_num_samples": vx.NUM_SAMPLES, "seeds": list(SCREEN_SEEDS) + [301], "models": {}}
    for m in MODELS:
        model = fm.load_final_model(m, "full42")
        codec = vx.Codec(train["X"], model.features)
        lime = vx.build_lime_explainer(train["X"], codec)
        tex = None
        if m in TREES:
            t0 = time.perf_counter()
            tex, kind = vx.build_tree_explainer(m, model.pipeline, vx.shap_background(train["X"], model.pipeline))
            t_build = time.perf_counter() - t0
        lime_t, shap_t = [], []
        for f in flows:
            row = X.loc[f]
            for seed in SCREEN_SEEDS + (301,):
                t0 = time.perf_counter()
                vx.lime_weights(lime, codec, model.pipeline, row, seed)
                lime_t.append(time.perf_counter() - t0)
            if tex is not None:
                t0 = time.perf_counter()
                vx.shap_weights(m, model.pipeline, tex, kind, X.loc[[f]], model.features, on_excess="flag")
                shap_t.append(time.perf_counter() - t0)
        lt = np.array(lime_t)
        st = np.array(shap_t) if shap_t else np.array([0.0])
        lime_mean = float(lt.mean())
        r = {"lime_calls": int(len(lt)), "lime_s_mean": round(lime_mean, 4), "lime_s_median": round(float(np.median(lt)), 4),
             "lime_s_p95": round(float(np.quantile(lt, 0.95)), 4), "mean_explanation_5_calls_s": round(5 * lime_mean, 3),
             "treeshap_s_mean": round(float(st.mean()), 4) if shap_t else None,
             "treeshap_build_s": round(t_build, 3) if tex is not None else None}
        r["screening_s"] = round(4 * lime_mean + (float(st.mean()) if shap_t else 0.0), 3)
        res["models"][m] = r
    res["peak_rss_mb"] = peak_rss_mb()
    res["explanations_stored"] = 0
    res["official_test_used"] = False
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = "timing_benchmark.json" if a.benchmark else "feasibility_counts.json"
    if (OUT / name).exists():
        raise SystemExit(f"{OUT / name} exists; refusing to overwrite")
    t0 = time.perf_counter()
    res = benchmark() if a.benchmark else counts()
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
