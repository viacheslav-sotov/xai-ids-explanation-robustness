"""G2 multi-seed search (experiments/unsw_v3_g2.py): equivalence with G4 for one seed, query accounting, prefix property."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_step6_g4 as g4
from experiments import unsw_v3_g2 as g2
from src.unsw import v3_data as vd

CATEGORICAL = {"proto": "tcp", "service": "-", "state": "FIN"}


@pytest.fixture(scope="module")
def policy():
    return g4.G4Policy(g4.load_g4())


@pytest.fixture(scope="module")
def original():
    rng = np.random.default_rng(3)
    vals = {}
    for f in vd.feature_order():
        vals[f] = CATEGORICAL.get(f, float(rng.integers(1, 200)))
    vals["sttl"], vals["dttl"] = 254.0, 252.0
    return pd.Series(vals, dtype=object)


def fake_explain(model_key, sample, row, seed):
    h = hashlib.sha256((repr([str(row[f]) for f in vd.feature_order()]) + f"|{seed}").encode()).digest()
    r = np.random.default_rng(int.from_bytes(h[:8], "little"))
    return {f: float(r.normal()) for f in vd.feature_order()}


def prob(model_key, row):
    return 0.9


def test_one_seed_reproduces_g4_greedy(policy, original):
    a = g4.shuffled_greedy(policy, "random_forest_full42", 7, original, prob, fake_explain, 101, 40, 11)
    b = g2.multiseed_shuffled_greedy(policy, "random_forest_full42", 7, original, prob, fake_explain, 101, 40, [11])
    assert a["calls"] == b["calls"] and a["stopped_reason"] == b["stopped_reason"] and a["feature_order"] == b["feature_order"]
    assert [(h["calls"], h["score"], h["changes"]) for h in a["history"]] == [(h["calls"], h["score"], h["changes"]) for h in b["history"]]


def test_one_seed_reproduces_g4_random(policy, original):
    a = g4.random_control(policy, "random_forest_full42", 7, original, prob, fake_explain, 201, 40, 11, 20)
    b = g2.multiseed_random_control(policy, "random_forest_full42", 7, original, prob, fake_explain, 201, 40, [11], 20)
    assert a["calls"] == b["calls"] and a["attempts"] == b["attempts"]
    assert [(h["calls"], h["score"], h["changes"]) for h in a["history"]] == [(h["calls"], h["score"], h["changes"]) for h in b["history"]]


@pytest.mark.parametrize("method", ["greedy", "random"])
def test_three_seed_accounting_and_prefix(policy, original, method):
    def run(budget):
        if method == "greedy":
            return g2.multiseed_shuffled_greedy(policy, "random_forest_full42", 7, original, prob, fake_explain, 102, budget, [11, 66, 77])
        return g2.multiseed_random_control(policy, "random_forest_full42", 7, original, prob, fake_explain, 202, budget, [11, 66, 77], 20)
    short, long_ = run(30), run(90)
    for out, budget in ((short, 30), (long_, 90)):
        assert out["calls"] <= budget and out["calls"] == 3 * (len(out["history"]) + 1)
        assert all(h["calls"] % 3 == 0 for h in out["history"])
    pre = [h for h in long_["history"] if h["calls"] <= 30]
    assert [(h["calls"], h["score"], h["changes"]) for h in pre] == [(h["calls"], h["score"], h["changes"]) for h in short["history"]]


def test_random_proposal_stream_does_not_depend_on_the_objective(policy, original):
    one = g2.multiseed_random_control(policy, "random_forest_full42", 7, original, prob, fake_explain, 203, 31, [11], 20)
    three = g2.multiseed_random_control(policy, "random_forest_full42", 7, original, prob, fake_explain, 203, 93, [11, 66, 77], 20)
    assert [h["changes"] for h in one["history"]] == [h["changes"] for h in three["history"]]


def test_mean_objective_matches_single_seed_scores(original):
    base = {s: fake_explain("m", 1, original, s) for s in (11, 66, 77)}
    cand = {s: fake_explain("m", 2, original, s + 1) for s in (11, 66, 77)}
    from experiments import unsw_targeted_spoofing as ts
    assert g2.multi_objective(base, cand) == pytest.approx(np.mean([ts.objective_score(base[s], cand[s]) for s in base]))


def test_spec_is_frozen_with_amendment():
    spec = g2.load_spec()
    g2.check_pins(spec)
    assert spec["run"]["attacker_seeds"] == [11, 66, 77]
    assert not set(spec["run"]["attacker_seeds"]) & set(spec["run"]["heldout_seeds"] + spec["run"]["confirmation_seeds"])
    assert spec["amendment"]["id"] == "G2-A1" and spec["run"]["tasks"] == 540
    assert spec["run"]["checkpoints"] == [25, 50, 75, 100, 150, 300]
