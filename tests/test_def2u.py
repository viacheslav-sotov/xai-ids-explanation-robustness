"""DEF-2-U separation and equivalence tests (spec experiments/def2u_spec_v3.json, "separation_controls")."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import def2u_attacker as att  # noqa: E402


def test_attacker_static_separation():
    from experiments import unsw_def2u_audit as au
    st = au.static_separation()
    assert st == {"disallowed_imports": [], "defender_seed_literals": [], "defender_path_literals": []}


def test_static_check_detects_planted_leaks(tmp_path):
    from experiments import unsw_def2u_audit as au
    bad = tmp_path / "bad.py"
    bad.write_text('"""doc mentions thresholds.json"""\nFORBIDDEN_PATH_PARTS = ("thresholds.json",)\nfrom experiments import unsw_v3_def2\n'
                   'SEEDS = (501, 502)\nP = "results/v3_runs_def2/def2_20261120_065635/parts.json"\n', encoding="utf-8")
    st = au.static_separation(bad)
    assert st["disallowed_imports"] == ["experiments.unsw_v3_def2"] and st["defender_seed_literals"] == [501, 502]
    assert len(st["defender_path_literals"]) == 1


def test_attacker_import_pulls_no_defender_module():
    code = ("import sys; sys.path.insert(0, r'%s'); from experiments import def2u_attacker as a; "
            "bad=[m for m in a.FORBIDDEN_MODULES if m in sys.modules]; print(bad); assert not bad") % ROOT
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr


def test_runtime_guard_blocks_defender_files_and_modules(tmp_path):
    allowed = tmp_path / "v3_runs_def2u" / "attacker_parts.json"
    allowed.parent.mkdir()
    allowed.write_text("{}", encoding="utf-8")
    thr = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635" / "thresholds.json"
    parts = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635" / "parts.json"
    d2a = ROOT / "results" / "v3_runs_def2_adaptive" / "d2a_20261124_000207" / "status.json"
    code = f"""
import sys; sys.path.insert(0, r'{ROOT}')
from experiments import def2u_attacker as a
a.install_guard()
open(r'{allowed}').read()
fails = 0
for p in (r'{thr}', r'{parts}', r'{d2a}'):
    try:
        open(p).read()
    except PermissionError:
        fails += 1
for m in ('experiments.unsw_v3_def2', 'experiments.unsw_def2_adaptive', 'experiments.unsw_def2u_evaluate'):
    sys.modules.pop(m, None)
    try:
        __import__(m)
    except PermissionError:
        fails += 1
try:
    import pandas as pd; pd.read_csv(r'{thr}')
except PermissionError:
    fails += 1
print(fails); assert fails == 7, fails
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_seeds_disjoint_from_study():
    from experiments import unsw_def2u_audit as au
    assert not (set(att.ATTACKER_SEEDS) | {7701}) & au.STUDY_SEEDS
    spec = json.loads(att.SPEC_PATH.read_text(encoding="utf-8"))
    assert tuple(spec["substitute_screen"]["seeds"]) == att.ATTACKER_SEEDS
    assert spec["attacker_draw"]["draw_seed"] == 7701


def test_search_functions_identical_to_def2_adaptive():
    from experiments import unsw_def2_adaptive as d2a
    for name in ("_entry", "adaptive_greedy", "adaptive_random", "adaptive_checkpoints"):
        assert inspect.getsource(getattr(att, name)) == inspect.getsource(getattr(d2a, name)), name
    assert (att.CALL_COST, att.MAX_ATTEMPTS) == (d2a.CALL_COST, d2a.MAX_ATTEMPTS)


class _StubPolicy:
    features = ["a", "b", "c"]
    steps = [0.1, 0.25]
    max_changed = 2
    max_relative = 0.5

    def mutate(self, cur, orig, f, d, step):
        p = cur.copy()
        p[f] = round(float(orig[f]) * (1 + d * step), 6)
        return p

    def key(self, row):
        return tuple(round(float(row[f]), 6) for f in self.features)

    def check(self, orig, cand):
        return sum(cand[f] != orig[f] for f in self.features) <= self.max_changed, ""

    def summary(self, orig, cand):
        return {"changes": {f: float(cand[f]) for f in self.features if cand[f] != orig[f]}}


def test_search_behaviour_identical_to_def2_adaptive():
    from experiments import unsw_def2_adaptive as d2a
    pol = _StubPolicy()
    orig = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0})
    explain = lambda k, s, row, seed: {f: float(row[f]) * (seed % 7 + 1) + i for i, f in enumerate(pol.features)}  # noqa: E731
    screen = lambda row: {"T": float(row["a"]), "flagged": bool(row["a"] > 1.05), "argmax": "S1a", "scores": {}}  # noqa: E731
    prob = lambda k, row: 0.9  # noqa: E731
    for mod_fn in ("adaptive_greedy", "adaptive_random"):
        a = getattr(att, mod_fn)(pol, "random_forest_full42", 5, orig, prob, explain, screen, 101, 51, 11)
        b = getattr(d2a, mod_fn)(pol, "random_forest_full42", 5, orig, prob, explain, screen, 101, 51, 11)
        assert a == b
        assert att.adaptive_checkpoints(a["history"], [26, 51], 51) == d2a.adaptive_checkpoints(b["history"], [26, 51], 51)


def test_substitute_transform_and_pac_match_def2_and_audit():
    from experiments import unsw_def2u_audit as au
    from experiments import unsw_v3_def2 as def2
    rng = np.random.default_rng(1)
    fit = {"S1a": rng.choice(np.linspace(0, 1, 11), 200).tolist(), "S1b": rng.random(200).tolist()}
    mine, theirs, own = att.SubTransform(fit), def2.Transform(pd.DataFrame(fit)), au.OwnT(fit)
    for s in [{"S1a": x, "S1b": y} for x, y in zip(rng.random(50) * 1.2, rng.random(50) * 1.2)] + [{"S1a": 0.5, "S1b": 0.0}]:
        t = mine.T(s)
        assert t == float(theirs.T(pd.DataFrame([s]))[0]) and abs(t - own.T(s)) < 1e-12
    for n in (20, 199):
        for alpha in (0.05, 0.3):
            assert att.pac_k(n, alpha) == def2.pac_k(n, alpha, 0.025) == au.own_pac_k(n, alpha, 0.025)
    assert att.pac_k(199) == 196


def test_query_model_exposes_predict_proba_only():
    class P:
        def predict_proba(self, X):
            return np.tile([0.2, 0.8], (len(X), 1))
        estimators_ = "internals"

    class M:
        features, sha256, feature_set, pipeline = ["x"], "h", "full42", P()
    qm = att.QueryModel(M())
    assert not hasattr(qm.pipeline, "estimators_") and not hasattr(qm, "_final")
    assert [k for k in vars(qm.pipeline)] == ["_predict_proba"]


def test_evaluator_refuses_before_freeze_and_twice(tmp_path):
    from experiments import unsw_def2u_evaluate as ev
    with pytest.raises(ev.D2UEvalError, match="not frozen"):
        ev.evaluate(tmp_path)
    (tmp_path / "evaluation_started.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ev.D2UEvalError, match="already"):
        ev.evaluate(tmp_path)


def test_attacker_refuses_changed_substitute_and_refreeze(tmp_path):
    (tmp_path / "substitute.json").write_text("{}", encoding="utf-8")
    (tmp_path / "substitute.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(att.D2UError, match="changed"):
        att._load_substitute(tmp_path)
    with pytest.raises(att.D2UError, match="already frozen"):
        att.calibrate(tmp_path)
    (tmp_path / "search_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(att.D2UError, match="already frozen"):
        att.search(tmp_path, 0, 1)


def test_checkpoint_counting_rule_matches_def2a():
    from experiments import unsw_def2u_evaluate as ev
    ck = pd.DataFrame({"flow": [1, 1, 2, 2], "checkpoint": [25, 500, 25, 500], "candidate_uid": ["a", "b", "c", None]})
    got = ev.flows_by_checkpoint(ck, {"a", "c"}, (25, 500))
    assert got == {25: {1, 2}, 500: set()}


def test_plan_tasks_540():
    flows = list(range(27))
    t = att.plan_tasks(flows, range(101, 111), range(201, 211))
    assert len(t) == 540 and len({x["task_id"] for x in t}) == 540
