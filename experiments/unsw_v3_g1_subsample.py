"""Frozen 27-flow subsample for the protocol-v3 search grids (G1, and G2-G4 if approved). Read-only for the data;
run under the guard:

    python experiments/run_guarded.py experiments/unsw_v3_g1_subsample.py

Rule (protocol v3 experiments.G1_physical_search.proposal and seeds.subsample; readiness report D-v3-9):
  source       the frozen 263-flow attack sample, read only through v3_sample.load_frozen_sample (pinned hashes)
  inputs       official id, attack_cat and flow type ONLY (flow_stratum = "tcp" if proto == "tcp" else "other").
               No prediction, E0 outcome, explanation or lattice information is read.
  draw         numpy.random.default_rng(2026), ONE generator for the whole subsample; categories in sorted order;
               3 per category, stratified by flow type with the same largest-remainder allocation and
               rng.choice(sorted ids, replace=False) as the 263-flow draw (unsw_v3_attack_sample.stratified_draw)
  output       results/v3_prep/g1_subsample/subsample.csv + subsample.json (ids, digest, CSV SHA-256); refuses to
               redraw once frozen
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_v3_attack_sample as smp  # noqa: E402
from src.unsw import v3_sample as vs  # noqa: E402

OUT = ROOT / "results" / "v3_prep" / "g1_subsample"
SEED = 2026
PER_CATEGORY = 3
COLUMNS = ["id", "attack_cat", "is_tcp", "short_flow", "no_reply", "tier", "group_id", "vector_sha256"]


def draw(sample: pd.DataFrame, seed: int = SEED, per_category: int = PER_CATEGORY) -> pd.DataFrame:
    frame = sample[["id", "attack_cat", "is_tcp"]].copy()
    frame["flow_stratum"] = np.where(frame["is_tcp"].astype(bool), "tcp", "other")
    rng = np.random.default_rng(seed)
    chosen = []
    for cat in sorted(frame["attack_cat"].unique()):
        chosen += smp.stratified_draw(rng, frame[frame["attack_cat"] == cat], per_category)
    return sample.set_index("id").loc[chosen].reset_index()[COLUMNS]


def subsample_digest(sub: pd.DataFrame) -> str:
    payload = "\n".join(f"{r.id}|{r.vector_sha256}|{r.attack_cat}" for r in sub.itertuples())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    protocol = json.loads((ROOT / "experiments" / "step6_protocol_v3.json").read_text(encoding="utf-8"))
    if protocol["seeds"]["subsample"] != SEED:
        raise SystemExit("protocol subsample seed differs from 2026")
    if (OUT / "subsample.json").exists():
        raise SystemExit(f"{OUT} already holds a frozen subsample; it is never redrawn")
    sample = vs.load_frozen_sample(protocol)
    sub = draw(sample)
    OUT.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "subsample.csv", index=False, lineterminator="\n")
    csv_sha = hashlib.sha256((OUT / "subsample.csv").read_bytes()).hexdigest()
    counts = sub.groupby("attack_cat").agg(n=("id", "size"), tcp=("is_tcp", "sum")).astype(int)
    info = {"rule": __doc__.split("Rule")[1].split("output")[0].strip(), "seed": SEED, "per_category": PER_CATEGORY,
            "source_sample_sha256": vs.sample_digest(sample), "source_sample_csv_sha256": protocol["attack_sample"]["sample_manifest_csv_sha256"],
            "official_ids": [int(i) for i in sub["id"]], "subsample_sha256": subsample_digest(sub), "subsample_csv_sha256": csv_sha,
            "by_category": {c: {"n": int(r.n), "tcp": int(r.tcp)} for c, r in counts.iterrows()},
            "tcp": int(sub["is_tcp"].sum()), "other": int((~sub["is_tcp"].astype(bool)).sum()),
            "short_flow": int(sub["short_flow"].sum()), "inputs_used": ["id", "attack_cat", "is_tcp"]}
    (OUT / "subsample.json").write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
