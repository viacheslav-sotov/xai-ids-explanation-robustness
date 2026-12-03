"""DISC-1: treatment invariants on the real training statistics, decision rule, seeds and spec status."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments import unsw_disc1 as d1

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "experiments" / "disc1_spec_v3.json").read_text(encoding="utf-8"))


def test_spec_frozen_and_complete():
    assert SPEC["status"].startswith("APPROVED")
    assert set(SPEC["treatments"]) == set(d1.TREATMENTS)
    assert SPEC["seeds"]["heldout"] == list(d1.HELDOUT) and SPEC["seeds"]["confirmation"] == list(d1.CONFIRM)
    assert SPEC["official_test_used"] is False


def test_mcnemar_exact_values():
    assert d1.mcnemar_exact(0, 0) == 1.0
    assert d1.mcnemar_exact(6, 0) == pytest.approx(2 * 0.5 ** 6)
    assert d1.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert d1.mcnemar_exact(3, 3) == 1.0


def test_decision_rule_with_twelve_flows():
    S0 = set(range(12))
    assert d1.decide(S0, set())["verdict"] == "supported"
    assert d1.decide(S0, {0, 1, 2})["verdict"] == "supported"          # keeps 3 = floor(12/4), b = 9, p = 0.0039
    assert d1.decide(S0, {0, 1, 2, 3})["verdict"] == "inconclusive"    # keeps 4
    assert d1.decide(S0, set(range(9)))["verdict"] == "not_supported"   # keeps 9 = ceil(36/4)
    assert d1.decide(S0, set(range(12)) | {50})["verdict"] == "not_supported"
    assert d1.decide(S0, {100, 101})["verdict"] == "inconclusive"       # c = 2 > 1


@pytest.fixture(scope="module")
def explainers():
    from experiments import unsw_nested_cv as ncv
    from src.unsw import v3_explain as vx
    from src.unsw import v3_final_models as fm
    train_X = ncv.load_v3_train(ncv.load_protocol())["X"]
    m = fm.load_final_model("random_forest", "full42")
    codec = vx.Codec(train_X, m.features)
    return {t: d1.build_explainer(t, train_X, codec) for t in d1.TREATMENTS}, m.features


def test_t1_changes_only_sttl_bins(explainers):
    ex, feats = explainers
    j = feats.index("sttl")
    t0, t1 = ex["T0"].discretizer, ex["T1"].discretizer
    assert list(t0.names[j]) == ["sttl <= 62.00", "62.00 < sttl <= 254.00", "sttl > 254.00"]
    assert list(t1.names[j]) == ["sttl <= 62.00", "sttl > 62.00"]
    for i in t0.names:
        if i == j:
            continue
        assert list(t0.names[i]) == list(t1.names[i])
        assert list(t0.means[i]) == list(t1.means[i]) and list(t0.stds[i]) == list(t1.stds[i])
        assert list(ex["T0"].feature_frequencies[i]) == list(ex["T1"].feature_frequencies[i])


def test_t4_changes_only_sttl_frequencies(explainers):
    ex, feats = explainers
    j = feats.index("sttl")
    assert list(ex["T4"].feature_frequencies[j]) == [1 / 3, 1 / 3, 1 / 3]
    assert ex["T0"].feature_frequencies[j][2] < 1e-3                     # the rare top bin in T0
    for i in ex["T0"].feature_frequencies:
        if i != j:
            assert list(ex["T0"].feature_frequencies[i]) == list(ex["T4"].feature_frequencies[i])
    for i in ex["T0"].discretizer.names:
        assert list(ex["T0"].discretizer.names[i]) == list(ex["T4"].discretizer.names[i])
        assert list(ex["T0"].discretizer.means[i]) == list(ex["T4"].discretizer.means[i])


def test_t2_keeps_rare_sttl_top_bin_and_t3_is_continuous(explainers):
    ex, feats = explainers
    j = feats.index("sttl")
    assert list(ex["T2"].discretizer.names[j])[-1] == "sttl > 254.00"
    assert ex["T3"].discretizer is None


def test_t0_settings_hash_is_v3():
    from src.unsw import v3_explain as vx
    assert d1.settings_hash("T0", 42) == vx.settings_hash(vx.lime_settings(42))
    assert len({d1.settings_hash(t, 42) for t in d1.TREATMENTS}) == 5
