"""Adaptive DEF-2 attacker (experiments/unsw_def2_adaptive.py): equivalence with G4, screen constraint, accounting, prefix."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_def2_adaptive as d2a
from experiments import unsw_step6_g4 as g4
from experiments import unsw_v3_def2 as def2
from src.unsw import v3_data as vd

CATEGORICAL = {"proto": "tcp", "service": "-", "state": "FIN"}
KEY = "random_forest_full42"


@pytest.fixture(scope="module")
def policy():
    return g4.G4Policy(g4.load_g4())


@pytest.fixture(scope="module")
def original():
    rng = np.random.default_rng(3)
    vals = {f: CATEGORICAL.get(f, float(rng.integers(1, 200))) for f in vd.feature_order()}
    vals["sttl"], vals["dttl"] = 254.0, 252.0
    return pd.Series(vals, dtype=object)


def fake_explain(model_key, sample, row, seed):
    h = hashlib.sha256((repr([str(row[f]) for f in vd.feature_order()]) + f"|{seed}").encode()).digest()
    r = np.random.default_rng(int.from_bytes(h[:8], "little"))
    return {f: float(r.normal()) for f in vd.feature_order()}


def prob(model_key, row):
    return 0.9


def never(row):
    return {"T": 0.1, "flagged": False}


def pseudo_screen(row):
    """Deterministic fake screen that flags about 40% of rows."""
    h = hashlib.sha256(repr([str(row[f]) for f in vd.feature_order()]).encode()).digest()
    t = h[0] / 255 * 1.6
    return {"T": t, "flagged": bool(t > 0.995)}


def _strip(hist):
    return [(h["calls"], h["score"], h["changes"]) for h in hist]


def test_cost1_never_flagging_reproduces_g4_greedy(policy, original):
    a = g4.shuffled_greedy(policy, KEY, 7, original, prob, fake_explain, 101, 40, 11)
    b = d2a.adaptive_greedy(policy, KEY, 7, original, prob, fake_explain, never, 101, 40, 11, cost=1)
    assert a["calls"] == b["calls"] and a["stopped_reason"] == b["stopped_reason"] and a["feature_order"] == b["feature_order"]
    assert _strip(a["history"]) == _strip(b["history"])
    assert g4._checkpoints(a["history"], [10, 25, 40], 40) == {k: {kk: v[kk] for kk in v if kk != "T"}
                                                              for k, v in d2a.adaptive_checkpoints(b["history"], [10, 25, 40], 40).items()}


def test_cost1_never_flagging_reproduces_g4_random(policy, original):
    a = g4.random_control(policy, KEY, 7, original, prob, fake_explain, 201, 40, 11, 20)
    b = d2a.adaptive_random(policy, KEY, 7, original, prob, fake_explain, never, 201, 40, 11, max_attempts=20 * 40, cost=1)
    assert a["calls"] == b["calls"] and a["attempts"] == b["attempts"] and a["stopped_reason"] == b["stopped_reason"]
    assert _strip(a["history"]) == _strip(b["history"])


def test_random_stream_equals_g4_at_cost5(policy, original):
    """With the fixed 2,000-attempt limit, the 99 candidates of a 500-call adaptive run are G4's 99 candidates at 100 calls."""
    a = g4.random_control(policy, KEY, 7, original, prob, fake_explain, 202, 100, 11, 20)
    b = d2a.adaptive_random(policy, KEY, 7, original, prob, fake_explain, pseudo_screen, 202, 500, 11)
    assert [(h["score"], h["changes"]) for h in a["history"]] == [(h["score"], h["changes"]) for h in b["history"]]
    assert [h["calls"] for h in b["history"]] == [1 + 5 * (i + 1) for i in range(len(b["history"]))]


@pytest.mark.parametrize("method", ["greedy", "random"])
def test_flagged_never_accepted_or_selected_and_accounting(policy, original, method):
    if method == "greedy":
        out = d2a.adaptive_greedy(policy, KEY, 7, original, prob, fake_explain, pseudo_screen, 103, 200, 11)
    else:
        out = d2a.adaptive_random(policy, KEY, 7, original, prob, fake_explain, pseudo_screen, 203, 200, 11)
    h = out["history"]
    assert out["calls"] == 1 + 5 * len(h) <= 200
    assert any(x["flagged"] for x in h) and any(not x["flagged"] for x in h)
    cps = d2a.adaptive_checkpoints(h, [26, 51, 101, 200], 200)
    for cp, best in cps.items():
        unflagged = [x for x in h if x["calls"] <= cp and not x["flagged"]]
        if best["candidate_is_original"]:
            assert not unflagged or max(x["score"] for x in unflagged) <= 0
        else:
            hit = [x for x in h if x["changes"] == best["changes"] and x["calls"] == best["at_call"]]
            assert hit and not hit[0]["flagged"] and best["best_score"] == max(x["score"] for x in unflagged)
    if method == "greedy":
        # the trajectory only moves through unflagged candidates: every accepted step's changes extend from an unflagged entry
        assert out["counts"]["flagged"] == sum(x["flagged"] for x in h)


@pytest.mark.parametrize("method", ["greedy", "random"])
def test_prefix_property(policy, original, method):
    def run(budget):
        if method == "greedy":
            return d2a.adaptive_greedy(policy, KEY, 7, original, prob, fake_explain, pseudo_screen, 104, budget, 11)
        return d2a.adaptive_random(policy, KEY, 7, original, prob, fake_explain, pseudo_screen, 204, budget, 11)
    short, long_ = run(101), run(251)
    assert _strip(short["history"]) == _strip([x for x in long_["history"] if x["calls"] <= 101])
    assert d2a.adaptive_checkpoints(short["history"], [26, 51, 101], 101) == d2a.adaptive_checkpoints(long_["history"], [26, 51, 101], 251)


def test_spec_frozen_pins_and_seeds():
    spec = d2a.load_spec()
    assert spec["status"].startswith("APPROVED")
    d2a.check_pins(spec)
    s = spec["search"]
    assert s["explanation_budget"] == 500 and s["checkpoints"] == [25, 50, 100, 125, 250, 500]
    assert {str(c): (c - 1) // d2a.CALL_COST for c in s["checkpoints"]} == s["candidates_at_checkpoint"]
    assert spec["evaluation"]["heldout_seeds"] == [22, 33, 44, 55] and spec["evaluation"]["confirmation_seeds"] == [401, 402, 403, 404]
    assert tuple(def2.SCREEN_SEEDS) == (501, 502, 503, 504)
    used = set(range(301, 346)) | set(range(411, 446)) | {11, 22, 33, 44, 55, 66, 77, 401, 402, 403, 404, 501, 502, 503, 504, 601, 602, 603, 604}
    assert not set(d2a.SECONDARY_SEEDS) & used


def test_frozen_threshold_reading():
    th = json.loads((d2a.DEF2_RUN / "thresholds.json").read_text(encoding="utf-8"))["models"]["random_forest"]
    assert th["thresholds"]["deployed_tau"] == 0.995
    tr = def2.Transform(pd.DataFrame({c: th["transform"]["fit_sorted"][c] for c in th["columns"]}))
    for c in th["columns"]:
        mx = max(th["transform"]["fit_sorted"][c])
        assert tr.u(c, np.array([mx]))[0] > 0.995 and tr.u(c, np.array([np.nextafter(mx, -1)]))[0] <= 0.995


def test_screening_seeds_context_restores():
    with d2a.screening_seeds((511, 512, 513, 514)):
        assert def2.SCREEN_SEEDS == (511, 512, 513, 514)
    assert tuple(def2.SCREEN_SEEDS) == (501, 502, 503, 504)
