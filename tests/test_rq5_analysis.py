"""RQ5 analysis and audit helpers (docs/rq5_analysis_spec.md)."""
import numpy as np
import pandas as pd
from pytest import approx

from experiments import unsw_rq5_analysis as ra
from experiments import unsw_rq5_audit as au
from src.unsw import v3_explain as vx


def _summary():
    rows = []
    for flow, (lj, sj) in {1: (1.0, 0.8), 2: (1.0, 0.9), 3: (0.9, 1.0)}.items():
        for k in range(2):
            rows.append({"sample_position": flow, "shap_pair_reliable": not (flow == 3 and k == 1),
                         "attack_cat": "DoS", "is_tcp": True, "tier": 1,
                         "rq5_lime_top10_jaccard": lj, "rq5_shap_top10_jaccard": sj - 0.1 * k,
                         "rq5_lime_spearman_rho": 0.99, "rq5_shap_spearman_rho": 0.95,
                         "rq5_lime_spearman_abs_tieaware": 0.99, "rq5_shap_spearman_abs_tieaware": np.nan if k else 0.95,
                         "rq5_lime_top1_changed": 0.0, "rq5_shap_top1_changed": float(k)})
    return pd.DataFrame(rows)


def test_flow_table_means_and_reliability_filter():
    ft = ra.flow_table(_summary(), reliable_only=True, agg="mean")
    assert list(ft.index) == [1, 2, 3]
    assert ft.loc[1, "shap_top10_jaccard"] == approx(0.75) and ft.loc[1, "diff_top10_jaccard"] == approx(0.25)
    assert ft.loc[3, "n_candidates"] == 1                  # unreliable pair excluded
    assert ft.loc[1, "shap_spearman_abs_tieaware"] == 0.95  # NaN skipped within the flow
    assert len(ra.flow_table(_summary(), reliable_only=False, agg="mean").loc[[3]]) == 1


def test_summarize_median_ci_and_signs_are_deterministic():
    ft = ra.flow_table(_summary(), True, "mean")
    a, b = ra.summarize(ft), ra.summarize(ft)
    assert a == b
    t = a["top10_jaccard"]
    assert t["diff_median"] == approx(0.15)
    assert t["flows_diff_pos"] == 2 and t["flows_diff_neg"] == 1
    assert t["diff_ci95"][0] <= t["diff_median"] <= t["diff_ci95"][1]
    assert "diff_ci95" not in ra.summarize(ft, with_ci=False)["top10_jaccard"]


def test_audit_metrics_match_the_e0_implementation():
    rng = np.random.default_rng(0)
    feats = [f"f{i}" for i in range(42)]
    for _ in range(50):
        a = dict(zip(feats, rng.normal(size=42)))
        b = {f: v + rng.normal(scale=0.3) for f, v in a.items()}
        b["f0"] = 0.0
        b["f1"] = 0.0                                       # exact-zero tie, as in TreeSHAP
        ref, got = vx.pair_metrics(a, b), au.metrics(a, b)
        for m in ("top10_jaccard", "spearman_rho", "spearman_abs_tieaware", "top1_agreement"):
            assert abs(ref[m] - got[m]) < 1e-12, m


def test_audit_median_and_percentile_match_numpy():
    x = np.random.default_rng(1).normal(size=101)
    assert abs(au.med(list(x)) - np.median(x)) < 1e-15
    assert abs(au.med(list(x[:100])) - np.median(x[:100])) < 1e-15
    for q in (2.5, 97.5):
        assert abs(au.pct(x, q) - np.percentile(x, q)) < 1e-12
