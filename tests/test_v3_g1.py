"""G1 on the v3 layer: frozen subsample rule, unchanged v2 task definition, backend isolation, approval gate, audit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_step6_runner as rn
from experiments import unsw_targeted_spoofing as ts
from experiments import unsw_v3_g1 as g1
from experiments import unsw_v3_g1_audit as audit
from experiments import unsw_v3_g1_subsample as gs
from src.unsw import v3_sample as vs

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "experiments" / "step6_g1_spec_v3.json").read_text(encoding="utf-8"))
P3 = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
P2 = json.loads((ROOT / "experiments" / "step6_protocol_v2.json").read_text(encoding="utf-8"))
frozen = pytest.mark.skipif(not (vs.SAMPLE_DIR / "sample_manifest.csv").exists(), reason="frozen sample not present")


@frozen
def test_subsample_is_the_pinned_draw_and_ignores_every_other_column():
    sample = vs.load_frozen_sample(P3)
    sub = gs.draw(sample)
    assert [int(i) for i in sub["id"]] == SPEC["subsample"]["official_ids"]
    assert gs.subsample_digest(sub) == SPEC["subsample"]["subsample_sha256"]
    noisy = sample.copy()
    rng = np.random.default_rng(7)
    outcome_like = [c for c in noisy.columns if c.startswith("p_") or (c.startswith("attack_") and c != "attack_cat")]
    assert outcome_like                                        # the per-model predictions are present and get scrambled
    for c in outcome_like:
        noisy[c] = rng.permutation(noisy[c].to_numpy())       # predictions / any outcome-like column cannot matter
    noisy["e0_outcome"] = rng.random(len(noisy))
    assert [int(i) for i in gs.draw(noisy)["id"]] == SPEC["subsample"]["official_ids"]
    assert sub.groupby("attack_cat").size().eq(3).all() and len(sub) == 27


def test_spec_keeps_the_original_g1_parameters():
    s = SPEC["search"]
    assert s["explanation_budgets"] == P2["explanation_budgets"] == [25, 50, 100]
    assert s["perturbation_budgets"] == P2["perturbation_budgets"] == ["A", "B"]
    assert s["methods"] == P2["grids"]["G1"]["methods"] == ["canonical", "shuffled", "multistart", "random"]
    assert s["order_seeds"] == P3["seeds"]["order"] and s["control_seeds"] == P3["seeds"]["control"]
    assert s["lime_search_seed"] == P3["seeds"]["lime_search"] and s["heldout_seeds"] == P3["seeds"]["lime_heldout"]
    assert s["confirmation_seeds"] == P3["seeds"]["lime_confirmation"] and s["max_random_attempts"] == P2["max_random_attempts"]
    ms = P2["strategies"]["multistart_greedy_v1"]
    assert s["multistart"] == {"restarts": ms["restarts"], "fair_share": ms["fair_share"], "include_canonical_first": ms["include_canonical_first"]}
    assert s["constraint_policy"] == "physical_v1" and s["search_objective"] == "single_seed"


def test_tasks_follow_the_v2_task_definition():
    sel = g1.selection_for(SPEC, [("random_forest", "full42")], [57194])
    tasks = rn.plan_tasks(sel)
    per = {m: sum(t.method == m for t in tasks) for m in ("canonical", "shuffled", "multistart", "random")}
    assert per == {"canonical": 2, "shuffled": 20, "multistart": 60, "random": 20}          # x2 perturbation budgets
    for t in tasks:
        if t.method == "multistart":
            assert t.checkpoints == (t.explanation_budget,)
        else:
            assert t.explanation_budget == 100 and t.checkpoints == (25, 50, 100)
    assert {t.control_seed for t in tasks if t.method == "random"} == set(P3["seeds"]["control"])
    assert not ({t.order_seed for t in tasks if t.order_seed} & {t.control_seed for t in tasks if t.control_seed})


def test_backend_patch_is_restored_even_after_an_error():
    before = {name: getattr(ts, name) for name in g1.PATCHED}
    backend = g1.V3Backend.__new__(g1.V3Backend)
    backend.lime = lambda *a, **k: {}
    with pytest.raises(RuntimeError):
        with backend.activate("random_forest_full42", 1):
            assert ts._call_explanation is not before["_call_explanation"]
            raise RuntimeError("boom")
    assert all(getattr(ts, name) is fn for name, fn in before.items())


def test_only_the_approved_scope_and_the_complete_selection_may_run(monkeypatch):
    assert SPEC["status"].startswith("APPROVED") and SPEC["approved_scopes"] == ["primary"]
    with pytest.raises(g1.G1Error, match="not approved"):
        g1.run("secondary")
    with pytest.raises(g1.G1Error, match="smoke only"):
        g1.run("primary", flows=[57194])
    unapproved = dict(SPEC, status="PROPOSED")
    monkeypatch.setattr(g1, "load_spec", lambda: unapproved)
    with pytest.raises(g1.G1Error, match="not approved"):
        g1.run("primary")


def test_p2_family_is_frozen_to_six_tests():
    assert SPEC["p2_family"] == [f"{m}_full42|{b}" for m in ("random_forest", "xgboost", "mlp") for b in ("A", "B")]
    assert set(SPEC["decisions"]) == {"D-v3-9", "D-v3-10a", "D-v3-10b", "D-G1-1", "D-G1-2", "D-G1-3", "D-G1-4"}


def test_by_id_addresses_rows_by_official_id():
    frame = pd.DataFrame({"a": [1.0, 2.0]}, index=[57194, 78054])
    x = g1.ById(frame)
    assert len(x) == 78055 and x.iloc[[78054]].iloc[0]["a"] == 2.0 and g1.ById(pd.Series(1, index=[5])).iloc[5] == 1


def test_audit_flags_a_charged_call_that_is_neither_cached_nor_fresh(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    summary = {"explanation_evaluations": 5, "explanations_served_from_cache": 2, "explanations_computed_fresh": 2,
               "accounting_consistent": True, "stopped_reason": "x", "objective_score": 0.1, "legal_moves_digest": "d"}
    spec = {"method": "random", "model_key": "m", "sample_position": 1, "budget_key": "B", "explanation_budget": 100}
    (tasks / "t.json").write_text(json.dumps({"status": "ok", "spec": spec, "summary": summary, "checkpoints": []}))
    assert any(p.startswith("A3") for p in audit.audit(tmp_path)["problems"])
