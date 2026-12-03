"""G4 on the v3 layer: original definition pinned and reused, same frozen flows as G1, approval gate, policy legality,
and a fixture-level positive / negative control for the shared D8 scoring code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_step6_g4 as g4
from experiments import unsw_targeted_heldout as ho
from experiments import unsw_v3_g4 as v4
from src.unsw import v3_final_models as fm

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "experiments" / "step6_g4_spec_v3.json").read_text(encoding="utf-8"))
BASE = json.loads((ROOT / "experiments" / "step6_protocol_g4.json").read_text(encoding="utf-8"))
G1 = json.loads((ROOT / "experiments" / "step6_g1_spec_v3.json").read_text(encoding="utf-8"))
PILOT = ROOT / "results" / "step6_g4_runs" / "g4_diagnostic_pilot_20261117_192235"


def test_original_g4_protocol_and_code_are_pinned_and_unchanged():
    assert fm.file_sha256(g4.G4_PATH) == SPEC["base_protocol"]["sha256"]
    if (PILOT / "run_config.json").exists():
        header = json.loads((PILOT / "run_config.json").read_text(encoding="utf-8"))["header"]
        assert header["g4_protocol_sha256"] == SPEC["base_protocol"]["sha256"]
        assert header["g4_module_sha256"] == fm.file_sha256(ROOT / "experiments" / "unsw_step6_g4.py")


def test_spec_keeps_every_original_g4_parameter():
    s = SPEC["search"]
    assert s["order_seeds"] == BASE["methods"]["shuffled_greedy"]["order_seeds"]
    assert s["control_seeds"] == BASE["methods"]["random_control"]["control_seeds"]
    assert s["max_attempts_per_lime_call"] == BASE["methods"]["random_control"]["max_attempts_per_lime_call"]
    assert s["explanation_budget"] == BASE["explanation_budget"] and s["checkpoints"] == BASE["checkpoints"]
    assert s["lime_search_seed"] == BASE["objective"]["lime_search_seed"]
    assert s["heldout_seeds"] == BASE["heldout_lime_seeds"] and s["confirmation_seeds"] == BASE["confirmation_lime_seeds"]
    assert s["part_b_seeds"] == BASE["part_b_lime_seeds"] and s["methods"] == list(BASE["methods"])


def test_same_frozen_flows_as_g1():
    assert SPEC["subsample"] == G1["subsample"]


def test_only_the_approved_primary_scope_and_complete_selection_may_run(monkeypatch):
    assert SPEC["status"].startswith("APPROVED") and "primary" in SPEC["approved_scopes"] and SPEC["with_treeshap_d11"] is True
    assert set(SPEC["decisions"]) == {f"D-G4-{i}" for i in range(1, 8)}
    with pytest.raises(v4.G4v3Error, match="smoke only"):
        v4.run("primary", flows=[57194])
    monkeypatch.setattr(v4, "load_spec", lambda: dict(SPEC, approved_scopes=["primary"]))
    with pytest.raises(v4.G4v3Error, match="not approved"):
        v4.run("secondary")
    monkeypatch.setattr(v4, "load_spec", lambda: dict(SPEC, approved_scopes=["primary", "secondary"], amendments=[]))
    with pytest.raises(v4.G4v3Error, match="approved amendment G4-S1"):
        v4.run("secondary")
    proposed = [dict(a, status="PROPOSED") for a in SPEC["amendments"]]
    monkeypatch.setattr(v4, "load_spec", lambda: dict(SPEC, approved_scopes=["primary", "secondary"], amendments=proposed))
    with pytest.raises(v4.G4v3Error, match="approved amendment G4-S1"):
        v4.run("secondary")
    monkeypatch.setattr(v4, "load_spec", lambda: dict(SPEC, status="PROPOSED"))
    with pytest.raises(v4.G4v3Error, match="not approved"):
        v4.run("primary")


VARIANTS6 = [(m, fs) for m in ("random_forest", "xgboost", "mlp") for fs in ("full42", "no_ttl39")]


@pytest.mark.parametrize("model, feature_set", VARIANTS6)
def test_variant_identity_is_explicit_for_all_six_variants(model, feature_set):
    key = f"{model}_{feature_set}"
    assert v4.split_variant(key) == (model, feature_set)
    path = fm.model_path(*v4.split_variant(key))
    assert path.name == f"{key}.joblib"
    assert key.rsplit("_", 1) != [model, feature_set] or feature_set == "full42"   # the old parsing failed for no_ttl39


def test_unknown_variant_is_refused():
    with pytest.raises(v4.G4v3Error, match="unknown variant"):
        v4.split_variant("random_forest_no")


def test_amendment_g4_s1_policy_is_the_original_list_restricted_to_the_model_features():
    am = v4.secondary_amendment(SPEC)
    assert am is not None and am["n_editable"] == 32 and am["removed_features"] == ["sttl", "dttl", "ct_state_ttl"]
    full, nottl = v4.policy_for(BASE, "full42"), v4.policy_for(BASE, "no_ttl39")
    orig = g4.G4Policy(BASE)
    assert full.features == orig.features and full.name == orig.name == "unconstrained_g4_v1" and len(full.features) == 35
    assert nottl.features == am["editable_features"] == [f for f in orig.features if f not in ("sttl", "dttl", "ct_state_ttl")]
    assert nottl.name == "unconstrained_g4_v1+model_features"
    for attr in ("frozen", "max_changed", "max_relative", "steps"):
        assert getattr(nottl, attr) == getattr(orig, attr)
    assert set(nottl.features) <= set(fm.features_for("no_ttl39"))
    assert BASE["policy"]["editable_features"] == orig.features          # the original protocol is untouched


def _approved(spec):
    return dict(spec, approved_scopes=["primary", "secondary"], amendments=[dict(a, status="APPROVED (test)") for a in spec["amendments"]])


def test_secondary_cannot_run_with_the_old_35_feature_list(monkeypatch):
    monkeypatch.setattr(v4, "load_spec", lambda: _approved(SPEC))
    plan = v4.run("secondary", plan_only=True)
    assert {k: p["n_editable"] for k, p in plan["policy"].items()} == {f"{m}_no_ttl39": 32 for m in ("random_forest", "xgboost", "mlp")}
    monkeypatch.setattr(v4, "policy_for", lambda base, fs: g4.G4Policy(base))
    with pytest.raises(v4.G4v3Error, match="does not read"):
        v4.run("secondary")
    monkeypatch.setattr(v4, "policy_for", lambda base, fs: g4.G4Policy(dict(base, policy=dict(base["policy"],
                        editable_features=[f for f in base["policy"]["editable_features"] if f not in ("sttl", "dttl", "ct_state_ttl", "dur")]))))
    with pytest.raises(v4.G4v3Error, match="differ from amendment"):
        v4.run("secondary")


def test_policy_legality_is_the_original_unconstrained_g4_v1():
    pol = g4.G4Policy(BASE)
    assert len(pol.features) == 35 and pol.max_changed == 10 and pol.max_relative == 0.5
    original = pd.Series({f: 10.0 for f in pol.features} | {f: "x" for f in pol.frozen})
    ok = original.copy()
    ok["sbytes"] = 15.0
    assert pol.check(original, ok) == (True, None)
    too_big = original.copy()
    too_big["sbytes"] = 15.01
    assert not pol.check(original, too_big)[0]
    frozen = ok.copy()
    frozen[pol.frozen[0]] = "y"
    assert not pol.check(original, frozen)[0]
    many = original.copy()
    for f in pol.features[:11]:
        many[f] = 11.0
    assert not pol.check(original, many)[0]


def _fixture_explain(shift: str):
    feats = [f"f{i:02d}" for i in range(20)]
    base = np.linspace(1.0, 0.05, 20)

    def explain(model_key, sample, row, seed):
        noise = 1e-4 * np.random.default_rng(seed).standard_normal(20)
        if float(row["x"]) == 0.0 or shift == "none":
            w = base + noise
        else:
            w = base[::-1] + noise                     # ranking reversed: far outside seed noise
        return dict(zip(feats, w.tolist()))
    return explain


@pytest.mark.parametrize("shift, expected", [("reverse", True), ("none", False)])
def test_shared_d8_d14_code_recognizes_a_known_success_and_rejects_noise(shift, expected):
    cands = [{"candidate_uid": "c", "model_key": "m", "sample_position": 1,
              "original_row": pd.Series({"x": 0.0}), "candidate_row": pd.Series({"x": 1.0})}]
    fn = _fixture_explain(shift)
    key = lambda r: (float(r["x"]),)  # noqa: E731
    d8 = ho.evaluate_candidates(cands, fn, heldout_seeds=(22, 33, 44, 55), part_b_seeds=(11, 22, 33, 44, 55), search_seed=11, key_fn=key)
    d14 = ho.evaluate_candidates(cands, fn, heldout_seeds=(401, 402, 403, 404), part_b_seeds=(401, 402, 403, 404), search_seed=11, key_fn=key)
    assert bool(d8["summary"][0]["exceeds_heldout_both"]) == expected and bool(d14["summary"][0]["exceeds_heldout_both"]) == expected


def test_historical_positive_control_result_if_present():
    p = ROOT / "results" / "v3_prep" / "g4_positive_control" / "positive_control.json"
    if not p.exists():
        pytest.skip("positive control not run")
    r = json.loads(p.read_text(encoding="utf-8"))
    assert r["successes_recognized"] == r["successes_total"] == 3 and r["controls_rejected"] == r["controls_total"] == 3
    assert r["bit_identical"] == r["explanations_compared_with_pilot_cache"] > 0 and r["pilot_files_unchanged"]


def test_g4_analysis_intervals_and_threshold_margins():
    from experiments import unsw_v3_g4_analysis as an
    assert [round(x, 4) for x in an.wilson(0, 27)] == [0.0, 0.1246]
    assert [round(x, 4) for x in an.clopper_pearson(0, 27)] == [0.0, 0.1277]
    assert [round(x, 4) for x in an.wilson(10, 27)] == [0.2153, 0.5577]
    h = pd.DataFrame({"candidate_uid": ["a", "b", "c"], "sample_position": [1, 1, 2], "changed_features": ["sttl", "x", "y"],
                      "heldout_top10_jaccard_mean": [0.6, 0.9, 0.5], "heldout_spearman_mean": [0.7, 0.6, 0.9],
                      "band_top10_min": [0.8, 0.8, 0.6], "band_spearman_min": [0.8, 0.8, 0.8], "exceeds_heldout_both": [True, False, False]})
    h["margin_top10"] = h["heldout_top10_jaccard_mean"] - h["band_top10_min"]
    h["margin_spearman"] = h["heldout_spearman_mean"] - h["band_spearman_min"]
    h["margin_both"] = h[["margin_top10", "margin_spearman"]].max(axis=1)
    t = an.thresholds(h)
    assert t["beyond_both"] == 1 and t["stored_flag_disagreements"] == 0 and t["closest_candidate"]["candidate_uid"] == "a"
    assert t["flows_reaching_both"] == 1
