"""Build the stand-in CSV for the P1 dry run (never the official test file).

    python experiments/run_guarded.py experiments/unsw_v3_official_test_standin.py

82,332 rows (the official test size) drawn with replacement (seed 8102) from the official TRAINING partition, with the
same columns, then deliberately perturbed so that every check of the P1 runner is exercised: 20 rows with an unseen
protocol value, 10 label-conflicting duplicates, and the raw category spelling "Backdoors". (The dtype-cast check is
covered by tests/test_v3_official_test.py.)
Output: results/v3_prep/official_test_dryrun/standin.csv (+ .sha256). Its numbers mean nothing.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.unsw import v3_data as vd  # noqa: E402

OUT = ROOT / "results" / "v3_prep" / "official_test_dryrun"


def main() -> None:
    df = vd.load_official_train()
    raw_cols = list(df.columns)
    rng = np.random.default_rng(8102)
    s = df.iloc[rng.integers(0, len(df), 82_332)].reset_index(drop=True).copy()
    s["id"] = np.arange(1, len(s) + 1)
    s.loc[:19, "proto"] = "zz_unseen"
    dup = s.iloc[100:110].copy()
    dup["label"] = 1 - dup["label"]
    s.iloc[110:120] = dup.to_numpy()
    s["attack_cat"] = s["attack_cat"].replace({"Backdoor": "Backdoors"})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "standin.csv"
    s[raw_cols].to_csv(path, index=False)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "standin.sha256").write_text(h + "\n", encoding="utf-8")
    print(h)


if __name__ == "__main__":
    main()
