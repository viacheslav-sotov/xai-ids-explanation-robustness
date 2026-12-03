"""P1 runner: statistics, single-read behaviour, refusal rules and endpoint completeness (no official data)."""

import builtins
import hashlib

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_v3_official_test as ot


def test_weighted_auc_and_ap_match_sklearn_with_ties_and_weights():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    s = np.round(rng.random(3000) * 0.6 + 0.4 * y, 2)          # many ties
    w = rng.integers(0, 4, 3000).astype(float)
    vals, inv = ot.score_groups(s)
    auc, ap = ot.weighted_auc_ap(inv, len(vals), y, w)
    assert auc == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)
    assert ap == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)


def test_wilson_and_rates():
    assert ot.wilson(12, 27) == pytest.approx([0.27586, 0.62687], abs=1e-5)
    r = ot.rates({"tp": 8, "fp": 2, "fn": 2, "tn": 88})
    assert r["f1"] == pytest.approx(0.8) and r["fpr"] == pytest.approx(2 / 90) and r["balanced_accuracy"] == pytest.approx((0.8 + 88 / 90) / 2)


def test_read_once_opens_once_and_stops_before_parsing_on_a_hash_mismatch(tmp_path, monkeypatch):
    p = tmp_path / "standin.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    opens = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opens.append(str(f)), real_open(f, *a, **k))[1])
    df, h = ot.read_once(p, hashlib.sha256(p.read_bytes()).hexdigest(), install_guard_after=False)
    assert len(df) == 1 and sum(o == str(p) for o in opens) == 1
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pytest.fail("parsed despite a hash mismatch"))
    with pytest.raises(ot.OfficialTestStop):
        ot.read_once(p, "0" * 64, install_guard_after=False)


def test_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(ot.lock, "is_installed", lambda: True)
    with pytest.raises(ot.OfficialTestStop, match="guard is installed"):
        ot.run(ot.OFFICIAL_FILE, ot.EXPECTED_SHA256, tmp_path, official=True, expected_rows=ot.EXPECTED_ROWS)
    monkeypatch.setattr(ot.lock, "is_installed", lambda: False)
    (tmp_path / "official_20990101_000000").mkdir()
    with pytest.raises(ot.OfficialTestStop, match="single-use"):
        ot.run(ot.OFFICIAL_FILE, ot.EXPECTED_SHA256, tmp_path, official=True, expected_rows=ot.EXPECTED_ROWS)
    with pytest.raises(ot.OfficialTestStop, match="only the official"):
        ot.run(tmp_path / "x.csv", ot.EXPECTED_SHA256, tmp_path / "o2", official=True, expected_rows=ot.EXPECTED_ROWS)
    with pytest.raises(ot.OfficialTestStop, match="must not use the official"):
        ot.run(ot.OFFICIAL_FILE, "0" * 64, tmp_path / "o3", official=False, expected_rows=None)
    assert ot.OPEN_COUNT["official"] == 0          # no refusal ever reached the file


class _Fake:
    def __init__(self, shift):
        self.shift = shift

    def predict_attack_proba(self, X):
        v = (X["sbytes"].to_numpy(float) % 97) / 97.0
        return np.clip(v + self.shift, 0, 1)


def test_endpoints_complete_and_bootstrap_deterministic():
    from src.unsw import v3_data as vd
    feats = vd.feature_order()
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({f: rng.integers(0, 50, n) for f in feats})
    for c in ("proto", "service", "state"):
        df[c] = rng.choice(["tcp", "udp", "-"], n)
    df["label"] = rng.integers(0, 2, n)
    df["attack_cat"] = np.where(df["label"] == 1, rng.choice(["DoS", "Exploits"], n), "Normal")
    models = {f"{m}|{fs}": _Fake(0.1 * i) for i, (m, fs) in enumerate((m, fs) for m in ot.MODELS for fs in ot.FEATURE_SETS)}
    train_hashes = set(vd.feature_hash(df.iloc[:50]).tolist())
    a, rows = ot.evaluate(df, models, train_hashes, 0.5, n_boot=40)
    b, _ = ot.evaluate(df, models, train_hashes, 0.5, n_boot=40)
    assert a == b
    assert set(a["models"]) == set(models) and len(a["models"]) == 8
    need = {"f1", "precision", "recall", "fpr", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "confusion",
            "recall_wilson95", "precision_wilson95", "fpr_wilson95", "accuracy_wilson95", "recall_by_category",
            "by_duplicate_status", "bootstrap95"}
    assert all(need <= set(v) for v in a["models"].values())
    assert set(a["ttl_comparison_full42_minus_no_ttl39"]) == set(ot.MODELS)
    assert a["data"]["rows_seen_in_training_side"] >= 50
    assert len(rows) == n and {f"p__{k}" for k in models} <= set(rows.columns)


def test_check_frame_casts_only_exactly_representable_columns():
    from src.unsw import v3_data as vd
    feats = vd.feature_order()
    train = pd.DataFrame({f: [1, 2, 3] for f in feats})
    for c in ("proto", "service", "state"):
        train[c] = ["tcp", "udp", "-"]
    test = train.copy()
    test["label"], test["attack_cat"] = [0, 1, 1], ["Normal", "DoS", "DoS"]
    test["sbytes"] = [1.0, 2.0, 3.0]
    test.loc[0, "proto"] = "zz"
    r = ot.check_frame(test, feats, train, expected_rows=3)
    assert r["dtype_casts"] == {"sbytes": "int64"} and r["unseen_categories"]["proto"] == {"rows": 1, "values": ["zz"]}
    bad = test.copy()
    bad["dbytes"] = [1.5, 2.0, 3.0]
    with pytest.raises(ot.OfficialTestStop, match="cannot be represented"):
        ot.check_frame(bad, feats, train, expected_rows=3)
    with pytest.raises(ot.OfficialTestStop, match="rows"):
        ot.check_frame(test, feats, train, expected_rows=4)
