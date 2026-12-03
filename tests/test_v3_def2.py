import numpy as np
import pandas as pd
import pytest

from experiments import unsw_v3_def2 as d2


def test_pac_order_statistics_match_the_specification():
    assert d2.pac_k(199) == 196
    assert d2.pac_k(149) == 147
    assert d2.pac_k(72) == 72
    assert d2.pac_k(71) is None


def test_tiers():
    assert d2.tier(499)["tier"] == "full" and d2.tier(498)["tier"] == "reduced"
    assert d2.tier(299)["c_cal"] == 149
    t = d2.tier(180)
    assert t["tier"] == "minimum" and t["c_cal"] >= 72 and t["c_fit"] + t["c_cal"] + t["v"] == 180
    assert d2.tier(179)["tier"] == "infeasible"


def test_transform_is_uncapped_and_handles_constant_scores():
    tr = d2.Transform(pd.DataFrame({"a": [0.1, 0.2, 0.3, 0.4], "b": [0.0, 0.0, 0.0, 0.0]}))
    assert tr.degenerate == ["b"]
    t = tr.T(pd.DataFrame({"a": [0.25, 0.4, 0.9], "b": [0.0, 0.0, 0.0]}))
    assert t[0] == pytest.approx(1.0)          # b at its constant -> 1; a -> 0.5
    assert t[2] == pytest.approx(1.5)          # a above the fit maximum keeps rising
    t2 = tr.T(pd.DataFrame({"a": [0.1], "b": [0.3]}))
    assert t2[0] == pytest.approx(1.3)


def test_thresholds_use_max_of_strata_and_strict_rule():
    rng = np.random.default_rng(0)
    th = d2.thresholds({"A": rng.random(199), "N": rng.random(199) * 2})
    assert th["A"]["k"] == 196 and th["N"]["k"] == 196
    assert th["deployed_tau"] == max(th["A"]["tau"], th["N"]["tau"])
    assert d2.thresholds({"A": rng.random(50), "N": rng.random(199)})["deployed_tau"] is None


def test_allocation_and_disjoint_draw():
    pool = pd.DataFrame({"id": range(100), "attack_cat": ["x"] * 60 + ["y"] * 39 + ["z"],
                         "vector_sha256": [str(i) for i in range(100)]})
    assert d2.allocate(10, {"x": 60, "y": 39, "z": 1}) == {"x": 6, "y": 4, "z": 0}
    parts = d2.draw_parts(pool, (10, 20, 30), np.random.default_rng(7301), stratify=True)
    ids = [set(p["id"]) for p in parts.values()]
    assert [len(i) for i in ids] == [10, 20, 30]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    again = d2.draw_parts(pool, (10, 20, 30), np.random.default_rng(7301), stratify=True)
    assert all(list(parts[k]["id"]) == list(again[k]["id"]) for k in parts)


# ---------- amendment DEF2-A1: encoding eligibility and calibration checkpoints ----------
from src.unsw import v3_explain as vx  # noqa: E402


def _codec():
    train = pd.DataFrame({"proto": ["tcp", "udp", "tcp"], "service": ["-", "dns", "http"], "state": ["FIN", "CON", "INT"],
                          "sbytes": [1.0, 2.0, 3.0]})
    return vx.Codec(train, ["proto", "service", "state", "sbytes"])


def _rows():
    return pd.DataFrame({"proto": ["tcp", "rtp", "udp", "tcp"], "service": ["-", "-", "smtp", "dns"],
                         "state": ["FIN", "INT", "CON", "CON"], "sbytes": [5.0, 5.0, 5.0, np.nan]}, index=[11, 23252, 13, 14])


def test_screenable_rule_rejects_unseen_categories_and_non_finite_values():
    ok = d2.screenable_mask(_codec(), _rows())
    assert list(ok) == [True, False, False, False]          # unseen proto, unseen service, NaN numeric
    with pytest.raises(ValueError):                           # the codec itself would fail on the rejected rows
        _codec().encode(_rows().loc[[23252]])


def test_unencodable_rows_stop_before_any_scoring(monkeypatch):
    called = []
    monkeypatch.setattr(d2, "screen", lambda *a, **k: called.append(1))
    parts = {"parts": {"xgboost|N": {"c_fit": {"ids": [11]}, "c_cal": {"ids": [11, 23252]}, "v": {"ids": [11]}}}}
    with pytest.raises(d2.EncodingStop):
        d2.preflight_parts(parts, _rows(), {"xgboost": _codec()})
    assert not called
    good = {"parts": {"xgboost|N": {"c_fit": {"ids": [11]}, "c_cal": {"ids": [11]}, "v": {"ids": [11]}}}}
    assert d2.preflight_parts(good, _rows(), {"xgboost": _codec()}) == {"xgboost|N:c_fit": 1, "xgboost|N:c_cal": 1, "xgboost|N:v": 1}


def _scores(ids, rng):
    return pd.DataFrame({"key": ids, "S1a": rng.random(len(ids)), "S1b": rng.random(len(ids)) / 3,
                         "S2a": rng.random(len(ids)), "S2b": rng.random(len(ids)), "shap_gap": rng.random(len(ids)) * 1e-9,
                         "shap_reliable": True}).set_index("key")


def _identity():
    return {"model": "xgboost", "model_sha256": "abc", "runner_sha256": "r", "parts_sha256": "p", "lime_settings_sha256": "l",
            "screen_seeds": [501, 502, 503, 504], "additivity_tol": 0.01, "fit_ids": list(range(100, 200)),
            "cal_ids": {"A": list(range(300, 499)), "N": list(range(600, 799))}}


def test_checkpoint_roundtrip_gives_identical_thresholds(tmp_path):
    rng = np.random.default_rng(3)
    ident = _identity()
    sf = _scores(ident["fit_ids"], rng)
    cal = {g: _scores(ids, rng) for g, ids in ident["cal_ids"].items()}
    cols = ["S1a", "S1b", "S2a", "S2b"]
    tr = d2.Transform(sf[cols])
    direct = d2.thresholds({g: tr.T(c[cols]) for g, c in cal.items()})
    assert d2.load_checkpoint(tmp_path, ident) is None
    d2.write_checkpoint(tmp_path, ident, {"fit_scores": sf.reset_index().to_dict("records"),
                                          "cal_scores": {g: c.reset_index().to_dict("records") for g, c in cal.items()},
                                          "timing": {"screenings": 498}})
    ck = d2.load_checkpoint(tmp_path, ident)
    pd.testing.assert_frame_equal(ck["fit"], sf)
    tr2 = d2.Transform(ck["fit"][cols])
    assert d2.thresholds({g: tr2.T(c[cols]) for g, c in ck["cal"].items()}) == direct
    assert not list(tmp_path.glob("*.tmp"))


def test_incompatible_tampered_or_partial_checkpoints_are_refused(tmp_path):
    rng = np.random.default_rng(4)
    ident = _identity()
    payload = {"fit_scores": _scores(ident["fit_ids"], rng).reset_index().to_dict("records"),
               "cal_scores": {g: _scores(ids, rng).reset_index().to_dict("records") for g, ids in ident["cal_ids"].items()},
               "timing": {}}
    d2.write_checkpoint(tmp_path, ident, payload)
    for change in ({"parts_sha256": "other"}, {"model_sha256": "other"}, {"runner_sha256": "other"},
                   {"fit_ids": list(range(101, 201))}):
        with pytest.raises(SystemExit):
            d2.load_checkpoint(tmp_path, {**ident, **change})
    j = tmp_path / "xgboost.json"
    j.write_text(j.read_text(encoding="utf-8").replace('"S1a": 0', '"S1a": 1', 1), encoding="utf-8")
    with pytest.raises(SystemExit):                            # tampered: hash mismatch
        d2.load_checkpoint(tmp_path, ident)
    (tmp_path / "xgboost.sha256").unlink()
    with pytest.raises(SystemExit):                            # partial: json without its hash
        d2.load_checkpoint(tmp_path, ident)
    short = {**payload, "fit_scores": payload["fit_scores"][:-1]}
    d2.write_checkpoint(tmp_path / "b", ident, short)
    with pytest.raises(SystemExit):                            # incomplete scores
        d2.load_checkpoint(tmp_path / "b", ident)
