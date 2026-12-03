"""E0 Budget B: shard partition, approval gate, E0-A seeding rule and pins."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments import unsw_v3_e0b as e0b

ROOT = Path(__file__).resolve().parents[1]


def test_partition_deterministic_disjoint_complete():
    cost = {f: float((f * 37) % 11 + 1) for f in range(1, 64)}
    a = e0b.partition(cost, 5, list(cost))
    b = e0b.partition(dict(reversed(list(cost.items()))), 5, list(reversed(list(cost))))
    assert a == b
    flat = sorted(f for s in a for f in s)
    assert flat == sorted(cost) and len(flat) == len(set(flat))
    loads = [sum(cost[f] for f in s) for s in a]
    assert max(loads) - min(loads) <= max(cost.values())


def test_spec_approved_and_pins_hold():
    spec = e0b.load_spec()
    assert spec["status"].startswith("APPROVED")
    assert spec["execution"]["shards"] == 5
    assert spec["expected_plan"]["unique_candidates"] == 26597
    e0b.check_pins(spec)                        # raises if any pinned file or the E0-A header identity changed


def test_unapproved_spec_is_refused(monkeypatch):
    monkeypatch.setattr(e0b, "load_spec", lambda: {"status": "DRAFT"})
    with pytest.raises(e0b.E0BError):
        e0b.preflight_check()


def test_seed_from_a_copies_only_planned_kept_entries(tmp_path):
    src_run = tmp_path / "a_run"
    src_run.mkdir()
    (src_run / "run_config.json").write_text(json.dumps({"header": {"v3_explain_sha256": "x"}}), encoding="utf-8")
    recs = [{"key": "k1", "explainer": "lime", "variant": "mlp_full42", "flow": 1, "seed": 22, "weights": {"a": 1.0}},
            {"key": "k2", "explainer": "lime", "variant": "mlp_full42", "flow": 2, "seed": 22, "weights": {"a": 2.0}},
            {"key": "k3", "explainer": "treeshap", "variant": "random_forest_full42", "flow": 1, "additivity_gap": 0.5, "weights": {"a": 3.0}},
            {"key": "k4", "explainer": "treeshap", "variant": "random_forest_full42", "flow": 1, "additivity_gap": 1e-6, "weights": {"a": 4.0}}]
    cache = src_run / "explanations_cache.jsonl"
    cache.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    spec = {"budget_a_reuse": {"cache": str(cache), "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(), "source_run": str(src_run)}}
    out = e0b.seed_from_a(tmp_path / "new.jsonl", spec, {"k1", "k3", "k4"})
    kept = [json.loads(l)["key"] for l in (tmp_path / "new.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kept == ["k1", "k4"]                 # k2 not planned; k3 above the v3-A1 reliability threshold
    assert out["lines_copied"] == 2


def test_seed_from_a_refuses_wrong_hash(tmp_path):
    cache = tmp_path / "c.jsonl"
    cache.write_text("", encoding="utf-8")
    spec = {"budget_a_reuse": {"cache": str(cache), "cache_sha256": "0" * 64, "source_run": str(tmp_path)}}
    with pytest.raises(e0b.E0BError):
        e0b.seed_from_a(tmp_path / "new.jsonl", spec, set())
