"""P3 design and comparison logic (no Argus, no Scapy, no UNSW-NB15 records needed for the design tests)."""

from collections import Counter
from itertools import combinations

import pytest

from experiments import unsw_p3_argus as p3


def test_base_flow_subset_is_the_fixed_balanced_half_fraction():
    flows = p3.base_flows()
    assert len(flows) == 24
    assert len({(f["proto"], f["spkts"], f["payload"], f["timing"], f["ttl"]) for f in flows}) == 24
    code = {"proto": {"tcp": 0, "udp": 1}, "payload": {"small": 0, "large": 1}, "timing": {"regular": 0, "jittered": 1},
            "ttl": {254: 0, 62: 1}}
    assert all(sum(code[k][f[k]] for k in code) % 2 == 0 for f in flows)
    assert Counter(f["spkts"] for f in flows) == {10: 8, 20: 8, 40: 8}
    for k in code:
        assert Counter(f[k] for f in flows).most_common()[0][1] == 12
    for a, b in combinations(code, 2):
        assert set(Counter((f[a], f[b]) for f in flows).values()) == {6}


def test_rounding_and_targets_match_the_physical_v1_lattice():
    assert p3.target(10, 0.25) == 12          # 12.5 rounds half to even
    assert p3.target(10, 0.10) == 11 and p3.target(20, 0.25) == 25 and p3.target(40, 0.10) == 44
    with pytest.raises(ValueError):
        p3.target(4, 0.10)                    # 4.4 -> 4: no change


def test_padding_distribution():
    assert p3.pad_distribution(17, 6) == [3, 3, 3, 3, 3, 2]
    assert sum(p3.pad_distribution(1234, 36)) == 1234


def test_every_edit_applies_and_respects_mtu():
    for f in p3.base_flows():
        base = p3.spec_counts(f, p3.build_specs(f))
        assert base["spkts"] == f["spkts"]
        for e in p3.EDITS:
            plan = p3.edit_plan(f, e, base["sbytes_frame"], "frame")
            pk = p3.build_specs(f, plan["pads"], plan["add"], plan["mode"])
            c = p3.spec_counts(f, pk)
            assert c["spkts"] == plan["spkts_target"]
            assert max(p3.frame_len(f["proto"], q.payload) - 14 for q in pk) <= 1500
            if e.startswith("B"):
                assert c["sbytes_frame"] == plan["sbytes_target"] and c["dur"] == pytest.approx(base["dur"])
            if e.endswith("i"):
                assert c["dur"] == pytest.approx(base["dur"])
            if e.endswith("a"):
                assert base["dur"] < c["dur"] <= base["dur"] + plan["add"] * p3.GAP + 1e-12
            if e == "C10":
                assert c["sbytes_frame"] == max(plan["sbytes_target"], base["sbytes_frame"] + plan["add"] * p3.min_packet_bytes(f["proto"], "frame"))


def test_insert_order_and_destination_packets():
    assert p3.insert_order(5) == [2, 3, 1, 4, 0]
    assert p3.insert_order(4) == [1, 2, 0, 3]
    f = p3.base_flows()[0]
    c = p3.spec_counts(f, p3.build_specs(f))
    k = f["data_pkts"]
    assert c["dpkts"] == -(-k // 2) + (2 if f["proto"] == "tcp" else 0)


def test_comparison_prediction_uses_the_unchanged_repair():
    cmp = pytest.importorskip("experiments.unsw_p3_argus_compare")
    try:
        import src.unsw.physical_repair  # noqa: F401  (imports the constraints module and its data)
    except FileNotFoundError:
        pytest.skip("training data not available here")
    base = {"sbytes": 1140.0, "spkts": 10.0, "dbytes": 1180.0, "dpkts": 5.0, "dur": 0.099, "smean": 114.0, "dmean": 236.0,
            "rate": 14 / 0.099, "sload": 1026 * 8 / 0.099, "dload": 0.0, "synack": 0.02, "ackdat": 0.005, "tcprtt": 0.025,
            "sinpkt": 11.0, "sjit": 385.8, "sttl": 254.0}
    p = cmp.predict(base, 1254, 10)                       # +10% sbytes
    assert p["smean"] == 125 and p["sload"] == pytest.approx((1254 - 125) * 8 / 0.099) and p["dur"] == 0.099
    p = cmp.predict(base, 1140, 11)                       # +10% spkts: sbytes unchanged, rate recomputed
    assert p["sbytes"] == 1140 and p["smean"] == 104 and p["rate"] == pytest.approx(15 / 0.099)
    assert cmp.agree("sload", 82909.09375, 1026 * 8 / 0.099) and not cmp.agree("dur", 0.099, 0.109)
