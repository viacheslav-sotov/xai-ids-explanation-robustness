import pandas as pd
import pytest

from experiments import unsw_v3_ss1_tier0 as t0


def test_intervals_match_reported_values():
    assert t0.wilson(0, 27) == [0.0, 0.1246]
    assert t0.clopper_pearson(0, 27) == [0.0, 0.1277]
    assert t0.wilson(12, 27) == [0.2759, 0.6269]


def test_reproduction_check_refuses_a_different_draw():
    a = pd.DataFrame({"id": [1, 2, 3]})
    t0.check_reproduction(a, a.copy())
    with pytest.raises(SystemExit):
        t0.check_reproduction(a, pd.DataFrame({"id": [1, 3, 2]}))


def test_flow_table_uses_held_out_band_margins():
    s = pd.DataFrame({"sample_position": [7, 7], "heldout_top10_jaccard_mean": [0.9, 0.7], "heldout_spearman_mean": [0.95, 0.8],
                      "exceeds_heldout_top10": [False, True], "exceeds_heldout_spearman": [False, True],
                      "exceeds_heldout_both": [False, True], "confirmed_lime_success": [False, False], "attack_cat": ["DoS", "DoS"]})
    b = pd.DataFrame({"sample_position": [7], "top10_jaccard_min": [0.82], "spearman_rho_min": [0.85]})
    ft = t0.flow_table(s, b, tree=False)
    assert ft.loc[7, "candidates"] == 2
    assert bool(ft.loc[7, "d8"]) and not bool(ft.loc[7, "d14"])
    assert ft.loc[7, "closest_margin_both"] == pytest.approx(-0.05)
