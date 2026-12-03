"""DEF-1 transfer evaluation (experiments/unsw_def1.py, spec experiments/def1_spec_v3.json)."""
import numpy as np

from experiments import unsw_def1 as d1

FEATS = [f"f{i}" for i in range(42)]


def _w(rng, scale=1.0):
    return {f: float(v) for f, v in zip(FEATS, rng.normal(scale=scale, size=42))}


def test_def1_seed_groups_are_disjoint_from_each_other_and_all_other_seeds():
    spec = d1.load_spec()
    S = d1.seeds(spec)
    allseeds = [s for g in S.values() for s in g]
    assert len(allseeds) == len(set(allseeds)) == 45
    assert S["D"] == [301, 302, 303, 304, 305]
    used = {s for g in spec["seed_independence"]["used_elsewhere"].values() for s in g}
    assert not set(allseeds) & used


def test_spec_frozen_and_measurement_sources_pinned():
    spec = d1.load_spec()
    assert spec["status"].startswith("APPROVED")
    for p, h in spec["measurement_rule"]["source_sha256"].items():
        assert d1.sha(d1.ROOT / p) == h


def test_mean_weights_is_elementwise_mean():
    rng = np.random.default_rng(0)
    ws = [_w(rng) for _ in range(5)]
    m = d1.mean_weights(ws)
    assert all(abs(m[f] - np.mean([w[f] for w in ws])) < 1e-15 for f in FEATS)


def test_band_shift_and_exceeds():
    rng = np.random.default_rng(1)
    base = {f: v * 10 for f, v in _w(rng).items()}
    groups = ["B1", "B2", "B3", "B4"]
    orig = {g: {f: v + rng.normal(scale=0.05) for f, v in base.items()} for g in groups}
    bd = d1.band(orig, groups)
    assert 0 < bd["top10_jaccard_min"] <= 1 and bd["spearman_rho_min"] <= 1
    same = d1.shift(orig, orig, groups)
    assert same["top10_jaccard_mean"] == 1.0 and not d1.exceeds(same, bd)
    other = {g: _w(np.random.default_rng(100 + k)) for k, g in enumerate(groups)}
    assert d1.exceeds(d1.shift(orig, other, groups), bd)


def test_exceeds_is_strict_on_both_measures():
    bd = {"top10_jaccard_min": 0.8, "spearman_rho_min": 0.9}
    assert not d1.exceeds({"top10_jaccard_mean": 0.8, "spearman_rho_mean": 0.5}, bd)
    assert not d1.exceeds({"top10_jaccard_mean": 0.5, "spearman_rho_mean": 0.9}, bd)
    assert d1.exceeds({"top10_jaccard_mean": 0.79, "spearman_rho_mean": 0.89}, bd)
