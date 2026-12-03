"""Cost benchmark for the Nov 30 proposals (E0 Budget B, LIME discretization study, MLP KernelSHAP feasibility).

Benchmark only: no experiment result is produced, nothing under results/ is written or read except the pinned
models, the frozen sample and the v3 training side. Output goes to the folder given by --out (outside the repository).
Run under the official-test guard:

    python experiments/run_guarded.py experiments/bench_nov30.py --mode explain --out <dir> [--tag t]
    python experiments/run_guarded.py experiments/bench_nov30.py --mode discretizers --out <dir>
    python experiments/run_guarded.py experiments/bench_nov30.py --mode kernelshap --out <dir>

Seeds used here (9001-9010) are outside every seed set of the study, so no benchmark value can be confused with
a result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import physical_repair as pr  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

SEEDS = list(range(9001, 9011))
VARIANTS = [(m, fs) for fs in ("full42", "no_ttl39") for m in ("random_forest", "xgboost", "mlp", "logistic_regression")]


def rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:
        return float("nan")


def setup():
    protocol = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
    sample = vs.load_frozen_sample(protocol)
    df = vd.load_official_train()
    X = df.set_index("id").loc[sample["id"], vd.feature_order()]
    train = ncv.load_v3_train(ncv.load_protocol())
    return sample, X, train["X"]


def bench_flows(sample: pd.DataFrame, X: pd.DataFrame, k: int = 3):
    """k flows spread over the Budget-B lattice-size distribution (min-size quantiles 0.25/0.5/0.75), deterministic."""
    sizes = {int(f): len(pr.valid_lattice_candidates(X.loc[f], "B")) for f in sample["id"]}
    s = pd.Series(sizes).sort_values(kind="mergesort")
    picks = [int(s.index[int(q * (len(s) - 1))]) for q in (0.25, 0.5, 0.75)][:k]
    return picks, {"lattice_size_B": {"min": int(s.min()), "median": float(s.median()), "max": int(s.max()), "total": int(s.sum())},
                   "picked": {str(f): sizes[f] for f in picks}}


def candidates(X: pd.DataFrame, flows, n_per_flow: int):
    out = []
    for f in flows:
        cands = pr.valid_lattice_candidates(X.loc[f], "B")
        idx = np.linspace(0, len(cands) - 1, num=min(n_per_flow, len(cands))).round().astype(int)
        out += [(f, cands[i][1]) for i in sorted(set(idx))]
    return out


def mode_explain(args, sample, X, Xtr):
    flows, dist = bench_flows(sample, X)
    cands = candidates(X, flows, args.n)
    res = {"mode": "explain", "tag": args.tag, "pid": os.getpid(), "flows": dist, "n_candidates": len(cands), "variants": {}}
    variants = [v for v in VARIANTS if not args.variants or f"{v[0]}_{v[1]}" in args.variants]
    for key in variants:
        m = fm.load_final_model(*key)
        codec = vx.Codec(Xtr, m.features)
        lex = vx.build_lime_explainer(Xtr, codec)
        t = []
        for i, (f, row) in enumerate(cands):
            t0 = time.perf_counter()
            vx.lime_weights(lex, codec, m.pipeline, row, SEEDS[i % len(SEEDS)])
            t.append(time.perf_counter() - t0)
        entry = {"lime_s": {"median": float(np.median(t)), "mean": float(np.mean(t)), "n": len(t)}}
        if key[0] in ("random_forest", "xgboost"):
            tex, kind = vx.build_tree_explainer(key[0], m.pipeline, vx.shap_background(Xtr, m.pipeline))
            ts = []
            for f, row in cands:
                t0 = time.perf_counter()
                vx.shap_weights(key[0], m.pipeline, tex, kind, row.to_frame().T.infer_objects(), m.features, return_gaps=True, on_excess="flag")
                ts.append(time.perf_counter() - t0)
            entry["treeshap_s"] = {"median": float(np.median(ts)), "mean": float(np.mean(ts)), "n": len(ts)}
        entry["rss_mb_after"] = rss_mb()
        res["variants"][f"{key[0]}_{key[1]}"] = entry
        del m, codec, lex
    return res


class _MergedTopBin:
    """Factory for a QuartileDiscretizer whose bins for ONE feature drop the boundaries at or above `cut`
    (so values on both sides of the old top boundary share a bin); all other features keep their quartile bins."""

    @staticmethod
    def make(training, categorical_idx, feature_names, feature, cut):
        from lime.discretize import QuartileDiscretizer

        class MergedQuartile(QuartileDiscretizer):
            def bins(self, data, labels):
                bins = super().bins(data, labels)
                j = self.to_discretize.index(feature_names.index(feature))
                bins[j] = np.array([b for b in bins[j] if b < cut])
                return bins

        return MergedQuartile(training, categorical_idx, feature_names, labels=None, random_state=0)


def lime_with(Xtr, codec, discretizer):
    from lime.lime_tabular import LimeTabularExplainer
    n = len(codec.features)
    kw = dict(training_data=codec.encode(Xtr), mode="classification", feature_names=codec.features, class_names=["Normal", "Attack"],
              categorical_features=codec.categorical_idx,
              categorical_names={i: codec.categories[c] for i, c in zip(codec.categorical_idx, codec.categorical)},
              kernel_width=np.sqrt(n) * vx.LIME_KERNEL_FACTOR, feature_selection="none", sample_around_instance=False, random_state=0)
    if discretizer == "continuous":
        return LimeTabularExplainer(discretize_continuous=False, **kw)
    if discretizer == "sttl_merged":
        tr = codec.encode(Xtr)
        d = _MergedTopBin.make(tr, codec.categorical_idx, codec.features, "sttl", 254.0)
        return LimeTabularExplainer(discretize_continuous=True, discretizer=d, **kw)
    return LimeTabularExplainer(discretize_continuous=True, discretizer=discretizer, **kw)


def mode_discretizers(args, sample, X, Xtr):
    m = fm.load_final_model("random_forest", "full42")
    codec = vx.Codec(Xtr, m.features)
    # minimal-intervention probe: frozen-sample flows with sttl == 254 and the same vector with sttl = 255 only
    flows = [int(f) for f in sample["id"] if X.loc[f, "sttl"] == 254][: args.n]
    res = {"mode": "discretizers", "flows_with_sttl_254_in_sample": int((X["sttl"] == 254).sum()), "probe_flows": flows, "variants": {}}
    for name in ("quartile", "sttl_merged", "decile", "continuous"):
        t0 = time.perf_counter()
        lex = lime_with(Xtr, codec, name)
        build = time.perf_counter() - t0
        info = {"build_s": build}
        if lex.discretizer is not None:
            info["sttl_bin_names"] = list(lex.discretizer.names[codec.features.index("sttl")])
        t, shifts = [], []
        for f in flows:
            o = X.loc[f].copy()
            c = o.copy()
            c["sttl"] = 255
            for s in SEEDS[:2]:
                t1 = time.perf_counter()
                wo = vx.lime_weights(lex, codec, m.pipeline, o, s)
                wc = vx.lime_weights(lex, codec, m.pipeline, c, s)
                t.append((time.perf_counter() - t1) / 2)
                pm = vx.pair_metrics(wo, wc)
                shifts.append({"flow": f, "seed": s, "top10_jaccard": pm["top10_jaccard"], "spearman_rho": pm["spearman_rho"]})
        info["lime_s_median"] = float(np.median(t))
        info["probe_same_seed_shift_benchmark_seeds_only"] = shifts
        res["variants"][name] = info
    res["note"] = "benchmark seeds 9001-9002 only; the probe shifts are NOT results (no band, no held-out seeds, no confirmation)"
    return res


def mode_kernelshap(args, sample, X, Xtr):
    import shap
    out = {"mode": "kernelshap", "variants": {}}
    for fs in ("full42", "no_ttl39"):
        m = fm.load_final_model("mlp", fs)
        codec = vx.Codec(Xtr, m.features)
        bg = codec.encode(Xtr.iloc[vx.background_positions(len(Xtr))])
        flows = [int(f) for f in sample["id"][: args.n]]
        times, top10 = [], {}
        for f in flows:
            row = X.loc[f]
            fn = lambda Z, row=row: m.pipeline.predict_proba(codec.decode(Z, row))[:, 1]
            ex = shap.KernelExplainer(fn, bg)
            for s in SEEDS[:2]:
                np.random.seed(s)
                t0 = time.perf_counter()
                v = ex.shap_values(codec.encode(row.to_frame().T), nsamples=args.nsamples, silent=True)
                times.append(time.perf_counter() - t0)
                v = np.asarray(v).reshape(-1)
                top10[(f, s)] = set(np.argsort(-np.abs(v), kind="mergesort")[:10].tolist())
        jac = [len(top10[(f, SEEDS[0])] & top10[(f, SEEDS[1])]) / len(top10[(f, SEEDS[0])] | top10[(f, SEEDS[1])]) for f in flows]
        out["variants"][f"mlp_{fs}"] = {"nsamples": args.nsamples, "background_rows": int(len(bg)), "seconds_median": float(np.median(times)),
                                        "seconds_max": float(np.max(times)), "n": len(times),
                                        "seed_to_seed_top10_jaccard_benchmark": {"min": float(min(jac)), "median": float(np.median(jac))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["explain", "discretizers", "kernelshap"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="single")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--nsamples", type=int, default=2048)
    ap.add_argument("--variants", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if ROOT in out.resolve().parents or out.resolve() == ROOT:
        raise SystemExit("benchmark output must be outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sample, X, Xtr = setup()
    setup_s = time.perf_counter() - t0
    res = {"explain": mode_explain, "discretizers": mode_discretizers, "kernelshap": mode_kernelshap}[a.mode](a, sample, X, Xtr)
    res.update({"setup_s": setup_s, "total_s": time.perf_counter() - t0, "rss_mb_end": rss_mb(), "official_test_used": False})
    p = out / f"bench_{a.mode}_{a.tag}.json"
    p.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}, default=str)[:2000])


if __name__ == "__main__":
    main()
