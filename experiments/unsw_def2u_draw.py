"""DEF-2-U EXPERIMENTER STEP: create the run folder and draw the attacker's own clean calibration alerts.

    python experiments/run_guarded.py experiments/unsw_def2u_draw.py --init            -> results/v3_runs_def2u/d2u_<stamp>/
    python experiments/run_guarded.py experiments/unsw_def2u_draw.py --init --smoke    -> small sizes, loosened alpha

This is the only DEF-2-U code that reads the defender's parts.json, and only to keep the attacker's sample disjoint from the
defender's C_fit, C_cal and V (ids, duplicate groups, vectors). It writes attacker_parts.json with the attacker's own ids only;
the attacker module reads nothing else from this step. draw_audit.json (experimenter record) holds the disjointness checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_v3_def2 as def2  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "def2u_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_def2u"
DEF2_RUN = ROOT / "results" / "v3_runs_def2" / "def2_20261120_065635"
DRAW_SEED = 7701
SIZES = {"A": (100, 199), "N": (100, 199)}
SMOKE_SIZES = {"A": (12, 20), "N": (12, 20)}
SMOKE_ALPHA = 0.3


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selection(spec, smoke: bool) -> dict:
    s = spec["search"]
    flows = [int(x) for x in g4v3.load_spec()["subsample"]["official_ids"]]
    sel = {"flows": flows, "order_seeds": list(range(101, 111)), "control_seeds": list(range(201, 211)), "budget": s["explanation_budget"],
           "checkpoints": s["checkpoints"], "search_seed": 11, "call_cost": 5, "max_attempts": s["max_attempts_random"],
           "alpha": 0.05, "attacker_seeds": spec["substitute_screen"]["seeds"], "draw_seed": DRAW_SEED, "smoke": smoke}
    if smoke:
        sel.update(flows=flows[:2], order_seeds=[101], control_seeds=[201], budget=51, checkpoints=[26, 51], alpha=SMOKE_ALPHA)
    return sel


def init_run(smoke: bool = False) -> Path:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    if not spec["status"].startswith("APPROVED"):
        raise SystemExit("spec not approved")
    if sha(DEF2_RUN / "parts.json") != (DEF2_RUN / "parts.sha256").read_text(encoding="utf-8").strip():
        raise SystemExit("defender parts.json changed")
    protocol, v3, df, split, sample = def2.load_context()
    train_X = ncv.load_v3_train(protocol)["X"]
    pools, meta = def2.pools(df, split, sample, v3, train_X)
    dparts = json.loads((DEF2_RUN / "parts.json").read_text(encoding="utf-8"))["parts"]
    out, audit = {}, {}
    rng = np.random.default_rng(DRAW_SEED)
    sizes = SMOKE_SIZES if smoke else SIZES
    for g in ("A", "N"):
        pool = pools[("random_forest", g)]
        d = dparts[f"random_forest|{g}"]
        d_ids = {int(i) for part in d.values() for i in part["ids"]}
        d_groups = set(pool.loc[pool["id"].isin(d_ids), "group_id"])
        left = pool[~pool["id"].isin(d_ids) & ~pool["group_id"].isin(d_groups)]
        parts = def2.draw_parts(left, sizes[g], rng, stratify=(g == "A"))
        out[g] = {name: {"ids": [int(i) for i in p["id"]], "group_ids": [int(x) for x in p["group_id"]],
                         "vector_sha256": list(p["vector_sha256"])} for name, p in parts.items()}
        a_ids = {i for p in out[g].values() for i in p["ids"]}
        a_groups = {x for p in out[g].values() for x in p["group_ids"]}
        a_vec = {v for p in out[g].values() for v in p["vector_sha256"]}
        d_vec = set(pool.loc[pool["id"].isin(d_ids), "vector_sha256"])
        audit[g] = {"pool": int(len(pool)), "pool_after_excluding_defender": int(len(left)), "drawn": {n: len(p["ids"]) for n, p in out[g].items()},
                    "disjoint_ids_from_defender": not (a_ids & d_ids), "disjoint_groups_from_defender": not (a_groups & d_groups),
                    "disjoint_vectors_from_defender": not (a_vec & d_vec),
                    "disjoint_from_X": not (a_ids & set(meta["x_ids"])), "c_fit_c_cal_disjoint": not (set(out[g]["c_fit"]["ids"]) & set(out[g]["c_cal"]["ids"]))}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run = OUTPUT_ROOT / f"d2u_{'smoke_' if smoke else ''}{stamp}"
    run.mkdir(parents=True)
    rn.atomic_write_text(run / "attacker_parts.json", rn.dumps({"draw_seed": DRAW_SEED, "sizes": sizes, "parts": out,
                                                                "note": "attacker's own clean calibration alerts (RF alerts, validation side)"}))
    sel = selection(spec, smoke)
    rn.atomic_write_text(run / "draw_audit.json", rn.dumps({"by_group": audit, "ok": all(all(v for k, v in a.items() if isinstance(v, bool)) for a in audit.values()),
                                                            "defender_parts_sha256": sha(DEF2_RUN / "parts.json")}))
    model = fm.load_final_model("random_forest", "full42")
    rn.atomic_write_text(run / "run_config.json", rn.dumps({
        "spec_sha256": sha(SPEC_PATH), "selection": sel, "attacker_parts_sha256": sha(run / "attacker_parts.json"),
        "model_sha256": model.sha256, "label": spec["label"], "official_test_used": False,
        "code_sha256": {p: sha(ROOT / p) for p in ("experiments/def2u_attacker.py", "experiments/unsw_def2u_draw.py", "experiments/unsw_step6_g4.py",
                                                   "experiments/unsw_v3_g4.py", "experiments/unsw_targeted_spoofing.py", "src/unsw/v3_explain.py")},
        "created_utc": datetime.now(timezone.utc).isoformat()}))
    if not json.loads((run / "draw_audit.json").read_text(encoding="utf-8"))["ok"]:
        raise SystemExit(f"draw audit failed: {run}")
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.init:
        print(init_run(a.smoke))
    else:
        ap.error("--init")


if __name__ == "__main__":
    main()
