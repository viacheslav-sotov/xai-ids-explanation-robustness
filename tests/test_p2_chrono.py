"""P2 selection rules (no raw data needed)."""

import numpy as np
import pandas as pd
import pytest

from experiments import unsw_p2_chrono as p2


def test_frozen_target_sizes():
    assert (p2.n_normal(p2.N_E), p2.N_E - p2.n_normal(p2.N_E)) == (44_800, 95_472)
    assert (p2.n_normal(p2.N_L), p2.N_L - p2.n_normal(p2.N_L)) == (11_200, 23_869)


def test_allocation_largest_remainder():
    a = p2.allocate(10, {"x": 61, "y": 38, "z": 1})
    assert sum(a.values()) == 10 and a == {"x": 6, "y": 4, "z": 0}


def _pool(seed=0):
    rng = np.random.default_rng(seed)
    n = 3000
    keys = pd.util.hash_pandas_object(pd.Series(rng.integers(0, 900, n)), index=False).to_numpy()  # uint64 keys, as in the build
    label = (keys % np.uint64(3) == 0).astype(int)    # groups are label-pure
    return pd.DataFrame({"label": label, "key": keys}, index=pd.Index(np.arange(n) + 10_000_000, name="rid"))


def test_r_select_matches_training_size_and_labels_and_isolates_groups():
    pool = _pool()
    t_train = pool["label"].to_numpy()[:2400]
    t_test = pool["label"].to_numpy()[2400:]
    rtr, rte, disc, short = p2.r_select(pool, t_train, t_test)
    P = pool.loc
    assert len(rtr) == len(t_train)
    assert int((P[rtr]["label"] == 0).sum()) == int((t_train == 0).sum())
    assert not set(P[rtr]["key"]) & set(P[rte]["key"])
    assert not set(rtr) & set(rte)
    for lab in (0, 1):
        assert int((P[rte]["label"] == lab).sum()) == int((t_test == lab).sum()) - short[lab]
    again = p2.r_select(pool, t_train, t_test)
    assert again[0] == rtr and again[1] == rte
    assert disc >= 0
