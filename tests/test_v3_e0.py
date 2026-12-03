"""E0 runner and frozen-sample loader: refusals and identities (no explanation is computed here)."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments import unsw_v3_e0 as e0
from src.unsw import v3_sample as vs

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
frozen = pytest.mark.skipif(not (vs.SAMPLE_DIR / "sample_manifest.csv").exists(), reason="frozen sample not present")


@frozen
def test_loader_accepts_only_the_pinned_sample():
    s = vs.load_frozen_sample(PROTOCOL)
    assert len(s) == 263 and vs.sample_digest(s) == PROTOCOL["attack_sample"]["sample_sha256"]


@frozen
def test_loader_refuses_a_changed_file_and_the_discarded_draw(tmp_path, monkeypatch):
    bad = copy.deepcopy(PROTOCOL)
    bad["attack_sample"]["sample_manifest_csv_sha256"] = "0" * 64
    with pytest.raises(vs.SampleError, match="pinned SHA-256"):
        vs.load_frozen_sample(bad)
    monkeypatch.setattr(vs, "DISCARDED_SAMPLE_DIGESTS", {PROTOCOL["attack_sample"]["sample_sha256"]})
    with pytest.raises(vs.SampleError, match="discarded draw"):
        vs.load_frozen_sample(PROTOCOL)


def test_the_discarded_first_draw_is_on_the_deny_list():
    assert "93a0f50e163f0c71d1d30a275ad26ad76322e5d4df94f8f6ac1cb00de6cd3522" in vs.DISCARDED_SAMPLE_DIGESTS


def test_e0_refuses_a_budget_the_protocol_does_not_approve(monkeypatch):
    p = copy.deepcopy(PROTOCOL)
    p["experiments"]["E0_exhaustive_physical_v1"]["approved_budgets"] = ["A"]
    monkeypatch.setattr(e0, "load_protocol", lambda: p)
    with pytest.raises(e0.E0Error, match="does not approve E0 Budget B"):
        e0.run("B", e0.PRIMARY)
    p["status"] = "PROPOSED"
    with pytest.raises(e0.E0Error, match="does not approve"):
        e0.run("A", e0.PRIMARY)


def test_variants_and_seeds_follow_the_protocol():
    assert [f"{m}_{fs}" for m, fs in e0.parse_variants(None)] == [
        "random_forest_full42", "xgboost_full42", "mlp_full42", "random_forest_no_ttl39", "xgboost_no_ttl39", "mlp_no_ttl39",
        "logistic_regression_full42", "logistic_regression_no_ttl39"]
    with pytest.raises(SystemExit):
        e0.parse_variants(["svm_full42"])
    seeds = PROTOCOL["seeds"]
    assert e0.SEARCH_SEED == seeds["lime_search"] and list(e0.HELDOUT) == seeds["lime_heldout"]
    assert list(e0.CONFIRM) == seeds["lime_confirmation"] and sorted(e0.PART_B) == sorted([seeds["lime_search"], *seeds["lime_heldout"]])


def test_e0_reuses_the_unchanged_v2_criteria():
    from experiments import unsw_step6_shap, unsw_targeted_heldout
    assert e0.ho is unsw_targeted_heldout and e0.sh is unsw_step6_shap
    assert unsw_targeted_heldout.HELDOUT_SEEDS == e0.HELDOUT


def test_candidate_identity_is_the_exact_42_value_vector():
    from src.unsw.v3_data import feature_order
    row = pd.Series({f: 1.0 for f in feature_order()} | {"proto": "tcp", "service": "-", "state": "FIN"})
    other = row.copy()
    other["sbytes"] = 1.0000000001
    assert e0.candidate_key(row) != e0.candidate_key(other) and e0.candidate_key(row) == e0.candidate_key(row.copy())


def _cache_line(key, explainer, variant, gap=None):
    rec = {"key": key, "explainer": explainer, "variant": variant, "flow": 1, "seed": 11, "weights": {"a": 1.0}}
    if gap is not None:
        rec["additivity_gap"] = gap
    return json.dumps(rec)


def _write_source(tmp_path, lines, v3_explain=None):
    run = tmp_path / "old_run"
    run.mkdir()
    (run / "explanations_cache.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if v3_explain is not None:
        (run / "run_config.json").write_text(json.dumps({"header": {"v3_explain_sha256": v3_explain}}), encoding="utf-8")
    return run / "explanations_cache.jsonl"


LINES = [_cache_line("lime_x", "lime", "xgboost_full42"), _cache_line("shap_x", "treeshap", "xgboost_full42", 2e-6),
         _cache_line("shap_rf", "treeshap", "random_forest_full42", 6e-3), _cache_line("shap_rf_nogap", "treeshap", "random_forest_full42"),
         _cache_line("shap_rf_big", "treeshap", "random_forest_no_ttl39", 0.0125), _cache_line("lime_rf", "lime", "random_forest_full42")]


def _kept(dest):
    return [json.loads(ln)["key"] for ln in dest.read_text(encoding="utf-8").splitlines()]


def test_seed_cache_verifies_the_hash_and_reuses_only_compatible_entries(tmp_path):
    from src.unsw import v3_final_models as fm
    src = _write_source(tmp_path, LINES)                                   # no run_config: unknown version
    with pytest.raises(e0.E0Error, match="does not match"):
        e0.seed_cache(tmp_path / "new.jsonl", str(src), "0" * 64)
    info = e0.seed_cache(tmp_path / "new.jsonl", str(src), fm.file_sha256(src))
    assert _kept(tmp_path / "new.jsonl") == ["lime_x", "shap_rf", "lime_rf"] and info["lines_copied"] == 3
    assert info["decisions"]["xgboost_full42|treeshap|drop_xgboost_gap_from_pre_margin_check"] == 1
    assert info["decisions"]["random_forest_full42|treeshap|drop_no_gap"] == 1
    assert info["decisions"]["random_forest_no_ttl39|treeshap|drop_gap_above_reliability_threshold"] == 1


def test_seed_cache_reuses_xgboost_treeshap_measured_against_the_margin(tmp_path):
    from src.unsw import v3_final_models as fm
    src = _write_source(tmp_path, LINES, v3_explain=next(iter(e0.XGB_MARGIN_CHECK_V3_EXPLAIN)))
    e0.seed_cache(tmp_path / "new.jsonl", str(src), fm.file_sha256(src))
    assert _kept(tmp_path / "new.jsonl") == ["lime_x", "shap_x", "shap_rf", "lime_rf"]


def test_d11_pairs_with_an_unreliable_explanation_are_indeterminate():
    summ = pd.DataFrame({"candidate_uid": list("abcd"), "sample_position": [1, 1, 2, 2],
                         "shap_additivity_gap_orig": [1e-5, 1e-5, 0.0125, 0.0125],
                         "shap_additivity_gap_cand": [1e-5, 0.0125, 1e-5, 1e-5],
                         "shap_success": [True, True, True, False]})
    out = e0.apply_d11_reliability(summ)
    assert out["d11_outcome"].tolist() == ["success", "indeterminate", "indeterminate", "indeterminate"]
    assert out["shap_success"].tolist() == [True, False, False, False]
    assert out["shap_success_unamended"].tolist() == [True, True, True, False]
    c = e0.d11_reliability_counts(out)
    assert c["d11_pairs"] == 4 and c["d11_reliable_pairs"] == 1 and c["d11_indeterminate_pairs"] == 3
    assert c["d11_indeterminate_due_to_original"] == 2 and c["d11_indeterminate_candidate_only"] == 1
    assert c["d11_flows_with_success"] == 1 and c["d11_flows_all_pairs_indeterminate"] == 1
    assert c["shap_originals_gap_gt_0.01"] == 1 and c["shap_candidates_gap_gt_0.01"] == 1


def test_seed_cache_cannot_be_combined_with_resume():
    with pytest.raises(e0.E0Error, match="cannot be combined"):
        e0.run("A", e0.PRIMARY, resume="somewhere", seed=("x", "y"))


def test_any_stop_is_recorded_in_status_json():
    import inspect
    src = inspect.getsource(e0.run)
    assert "except Exception as exc" in src and '"failed"' in src
