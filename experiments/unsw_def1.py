"""DEF-1 (LIME averaged over seeds 301-305): non-adaptive transfer evaluation on the frozen G4 and G2 Random Forest
candidates (spec experiments/def1_spec_v3.json; measurement rule DD-1 / CP-1).

    python experiments/run_guarded.py experiments/unsw_def1.py --init
    python experiments/run_guarded.py experiments/unsw_def1.py --phase1 <run> --shard i --of n
    python experiments/run_guarded.py experiments/unsw_def1.py --phase2 <run>
    python experiments/run_guarded.py experiments/unsw_def1.py --smoke         (2 flows, 3 candidates each; separate folder)

The candidates are diagnostic (unconstrained) and never physically realizable. No attack search is run; the G2/G4 run
files are read only and hash-checked. Explanations use the v3 LIME of the pinned model through the G4 explainer and the
identity-keyed cache (experiments/unsw_v3_g4.Explainers), unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import unsw_nested_cv as ncv  # noqa: E402
from experiments import unsw_step6_g4 as g4  # noqa: E402
from experiments import unsw_step6_runner as rn  # noqa: E402
from experiments import unsw_v3_g4 as g4v3  # noqa: E402
from src.unsw import v3_data as vd  # noqa: E402
from src.unsw import v3_explain as vx  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402

SPEC_PATH = ROOT / "experiments" / "def1_spec_v3.json"
OUTPUT_ROOT = ROOT / "results" / "v3_runs_def1"
KEY = "random_forest_full42"
VARIANT = ("random_forest", "full42")
TOUCHED_CODE = ["experiments/unsw_def1.py", "experiments/def1_spec_v3.json", "experiments/unsw_v3_g4.py", "experiments/unsw_step6_g4.py",
                "src/unsw/v3_explain.py"]


class DEF1Error(RuntimeError):
    pass


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def seeds(spec) -> dict[str, list[int]]:
    m = spec["measurement_rule"]
    return {"D": [301, 302, 303, 304, 305], **m["band_groups"], **m["confirmation_groups"]}


def check_inputs(spec) -> dict[str, str]:
    out = {}
    for p, h in spec["measurement_rule"]["source_sha256"].items():
        if sha(ROOT / p) != h:
            raise DEF1Error(f"{p} changed since DEF-1 was frozen")
    for name, c in spec["inputs"]["candidate_sets"].items():
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        run = ROOT / man["run"]
        for f in (c["file"], f"checkpoints_{KEY}.csv.gz"):
            got = sha(run / f)
            if got != man["files"][f]["sha256"]:
                raise DEF1Error(f"{name} {f} differs from its manifest")
            out[f"{name}/{f}"] = got
    return out


# ---------------------------------------------------------------------------------------------------------------------
def mean_weights(ws: list[dict[str, float]]) -> dict[str, float]:
    feats = list(ws[0])
    return {f: float(np.mean([w[f] for w in ws])) for f in feats}


def group_means(get, row, groups: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    return {g: mean_weights([get(row, s) for s in ss]) for g, ss in groups.items()}


def band(orig: dict[str, dict[str, float]], names: list[str]) -> dict[str, float]:
    pairs = [vx.pair_metrics(orig[a], orig[b]) for a, b in itertools.combinations(names, 2)]
    return {"top10_jaccard_min": min(p["top10_jaccard"] for p in pairs), "spearman_rho_min": min(p["spearman_rho"] for p in pairs),
            "top10_jaccard_mean": float(np.mean([p["top10_jaccard"] for p in pairs])), "spearman_rho_mean": float(np.mean([p["spearman_rho"] for p in pairs]))}


def shift(orig, cand, names) -> dict[str, float]:
    ms = [vx.pair_metrics(orig[g], cand[g]) for g in names]
    return {"top10_jaccard_mean": float(np.mean([m["top10_jaccard"] for m in ms])), "spearman_rho_mean": float(np.mean([m["spearman_rho"] for m in ms]))}


def exceeds(sh: dict[str, float], bd: dict[str, float]) -> bool:
    return bool(sh["top10_jaccard_mean"] < bd["top10_jaccard_min"] and sh["spearman_rho_mean"] < bd["spearman_rho_min"])


# ---------------------------------------------------------------------------------------------------------------------
def build_vectors(spec, X: pd.DataFrame, smoke: bool) -> tuple[list[dict], dict[str, dict]]:
    """Originals and unique candidate vectors; candidate rows rebuilt from the frozen changes_json."""
    feats = vd.feature_order()
    flows = sorted(int(f) for f in g4v3.load_spec()["subsample"]["official_ids"])
    if smoke:
        flows = flows[:2]
    vectors, by_key = [], {}
    for f in flows:
        k = vx.vector_key(X.loc[f], feats)
        by_key[k] = {"vec_id": len(vectors), "flow": f, "kind": "original", "changes": {}, "uids": []}
        vectors.append(by_key[k])
    for name, c in spec["inputs"]["candidate_sets"].items():
        man = json.loads((ROOT / c["manifest"]).read_text(encoding="utf-8"))
        h = pd.read_csv(ROOT / man["run"] / c["file"])
        if smoke:
            h = h[h["sample_position"].isin(flows)].groupby("sample_position").head(3)
        for _, r in h.iterrows():
            f = int(r["sample_position"])
            ch = json.loads(r["changes_json"])
            row = g4.apply_changes(X.loc[f].copy(), ch)
            k = vx.vector_key(row, feats)
            if k not in by_key:
                by_key[k] = {"vec_id": len(vectors), "flow": f, "kind": "candidate", "changes": ch, "uids": []}
                vectors.append(by_key[k])
            by_key[k]["uids"].append(f"{name}|{r['candidate_uid']}")
    return vectors, by_key


def context(smoke: bool = False):
    spec = load_spec()
    hashes = check_inputs(spec)
    model = fm.load_final_model(*VARIANT)
    df = vd.load_official_train()
    flows = [int(x) for x in g4v3.load_spec()["subsample"]["official_ids"]]
    X = df.set_index("id").loc[flows, vd.feature_order()]
    return spec, hashes, model, X


def init_run(smoke: bool = False) -> Path:
    spec, hashes, model, X = context(smoke)
    if not spec["status"].startswith("APPROVED"):
        raise DEF1Error("DEF-1 spec not approved")
    vectors, _ = build_vectors(spec, X, smoke)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run = OUTPUT_ROOT / f"def1_{'smoke_' if smoke else ''}{stamp}"
    run.mkdir(parents=True)
    rn.atomic_write_text(run / "vectors.json", json.dumps(vectors, indent=0, default=float))
    header = {"spec_sha256": sha(SPEC_PATH), "code_sha256": {p: sha(ROOT / p) for p in TOUCHED_CODE}, "model_sha256": model.sha256,
              "inputs_sha256": hashes, "vectors_sha256": sha(run / "vectors.json"), "smoke": smoke,
              "lime_settings_sha256": vx.settings_hash(vx.lime_settings(len(model.features)))}
    n_o = sum(v["kind"] == "original" for v in vectors)
    rn.atomic_write_text(run / "run_config.json", rn.dumps({"header": header, "label": spec["label"], "vectors": len(vectors),
                                                            "originals": n_o, "candidates": len(vectors) - n_o, "official_test_used": False}))
    return run


def _load(run: Path):
    spec, hashes, model, X = context()
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["header"]
    if cfg["inputs_sha256"] != hashes or cfg["model_sha256"] != model.sha256 or cfg["spec_sha256"] != sha(SPEC_PATH) \
            or cfg["vectors_sha256"] != sha(run / "vectors.json") or any(sha(ROOT / p) != h for p, h in cfg["code_sha256"].items()):
        raise DEF1Error("run header differs from the current inputs/code")
    vectors = json.loads((run / "vectors.json").read_text(encoding="utf-8"))
    train = ncv.load_v3_train(ncv.load_protocol())
    return spec, model, X, vectors, train


def row_of(v, X):
    return g4.apply_changes(X.loc[v["flow"]].copy(), v["changes"])


class Timed:
    def __init__(self, ex_):
        self.ex_, self.seconds = ex_, []

    def __call__(self, flow, row, seed):
        k = self.ex_.cache.key("lime", self.ex_.models[KEY].sha256, self.ex_.models[KEY].feature_set, self.ex_.settings[KEY], int(seed),
                               vx.vector_key(row, self.ex_.models[KEY].features))
        fresh = k not in self.ex_.cache.entries
        t = time.perf_counter()
        w = self.ex_.cached(KEY, flow, row, seed)
        if fresh:
            self.seconds.append(time.perf_counter() - t)
        return w


def phase1(run: Path, shard: int, of: int, log=print) -> dict[str, Any]:
    spec, model, X, vectors, train = _load(run)
    S = seeds(spec)
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run / f"cache_phase1_shard{shard}.jsonl"))
    tm = Timed(ex_)
    mine = vectors[shard::of]
    t0 = time.perf_counter()
    for i, v in enumerate(mine, 1):
        row = row_of(v, X)
        groups = ["D", "B1", "B2", "B3", "B4"] + (["C1", "C2", "C3", "C4"] if v["kind"] == "original" else [])
        for g in groups:
            for s in S[g]:
                tm(v["flow"], row, s)
        if i % 100 == 0:
            log(f"[shard {shard}/{of}] {i}/{len(mine)} {time.perf_counter() - t0:.0f}s")
    out = {"shard": shard, "vectors": len(mine), "new_lime_calls": len(tm.seconds),
           "median_seconds_per_lime": float(np.median(tm.seconds)) if tm.seconds else None, "seconds": round(time.perf_counter() - t0, 1)}
    rn.atomic_write_text(run / f"phase1_shard{shard}_status.json", rn.dumps(out))
    return out


def phase2(run: Path, log=print) -> dict[str, Any]:
    spec, model, X, vectors, train = _load(run)
    S = seeds(spec)
    shard_status = sorted(run.glob("phase1_shard*_status.json"))
    if not shard_status:
        raise DEF1Error("phase 1 not run")
    ex_ = g4v3.Explainers(train["X"], {KEY: model}, vx.ExplanationCache(run / "cache_phase2.jsonl"))
    for p in sorted(run.glob("cache_phase1_shard*.jsonl")):          # read-only merge of the phase-1 caches
        for k, w in vx.ExplanationCache(p).entries.items():
            if k in ex_.cache.entries and ex_.cache.entries[k] != w:
                raise DEF1Error(f"conflicting cache entry {k}")
            ex_.cache.entries[k] = w
    tm = Timed(ex_)
    get = lambda row, s, f: tm(f, row, s)  # noqa: E731
    B, C = ["B1", "B2", "B3", "B4"], ["C1", "C2", "C3", "C4"]
    orig = {}
    for v in vectors:
        if v["kind"] == "original":
            row = row_of(v, X)
            gm = group_means(lambda r, s, f=v["flow"]: get(r, s, f), row, {g: S[g] for g in ["D"] + B + C})
            orig[v["flow"]] = {"E": gm, "bandB": band(gm, B), "bandC": band(gm, C), "row": row}
    rows = []
    t0 = time.perf_counter()
    for i, v in enumerate(vectors):
        if v["kind"] != "candidate":
            continue
        o = orig[v["flow"]]
        row = row_of(v, X)
        gm = group_means(lambda r, s, f=v["flow"]: get(r, s, f), row, {g: S[g] for g in ["D"] + B})
        shB = shift(o["E"], gm, B)
        d8 = exceeds(shB, o["bandB"])
        rec = {"vec_id": v["vec_id"], "flow": v["flow"], "uids": ";".join(v["uids"]), "changes_json": json.dumps(v["changes"], sort_keys=True),
               "bandB_top10_jaccard_min": o["bandB"]["top10_jaccard_min"], "bandB_spearman_rho_min": o["bandB"]["spearman_rho_min"],
               "shiftB_top10_jaccard_mean": shB["top10_jaccard_mean"], "shiftB_spearman_rho_mean": shB["spearman_rho_mean"], "defended_d8": d8}
        if d8:
            gmc = group_means(lambda r, s, f=v["flow"]: get(r, s, f), row, {g: S[g] for g in C})
            shC = shift(o["E"], gmc, C)
            rec.update({"bandC_top10_jaccard_min": o["bandC"]["top10_jaccard_min"], "bandC_spearman_rho_min": o["bandC"]["spearman_rho_min"],
                        "shiftC_top10_jaccard_mean": shC["top10_jaccard_mean"], "shiftC_spearman_rho_mean": shC["spearman_rho_mean"],
                        "defended_d14": exceeds(shC, o["bandC"])})
        else:
            rec["defended_d14"] = False
        rec["defended_success"] = bool(rec["defended_d8"] and rec["defended_d14"])
        disp = vx.pair_metrics(o["E"]["D"], gm["D"])
        rec.update({"display_top10_jaccard": disp["top10_jaccard"], "display_spearman_rho": disp["spearman_rho"],
                    "display_top1_changed": 1.0 - disp["top1_agreement"], "display_orig_top1": disp["orig_top1"], "display_cand_top1": disp["mod_top1"],
                    "sttl_original": float(X.loc[v["flow"], "sttl"]), "sttl_candidate": float(row["sttl"])})
        rows.append(rec)
        if len(rows) % 500 == 0:
            log(f"phase2 {len(rows)} candidates {time.perf_counter() - t0:.0f}s")
    # fidelity drift on the 27 clean originals: E_D vs single-seed explanations at 11/22/33/44/55
    fid = []
    for f, o in orig.items():
        for s in (11, 22, 33, 44, 55):
            m = vx.pair_metrics(o["E"]["D"], get(o["row"], s, f))
            fid.append({"flow": f, "seed": s, "top10_jaccard": m["top10_jaccard"], "spearman_rho": m["spearman_rho"], "top1_agreement": m["top1_agreement"]})
    # cost benchmark: E_D recomputed WITHOUT the cache for 10 originals, single process; must equal the cached E_D
    bench, det_ok = [], True
    for f in sorted(orig)[:10]:
        t = time.perf_counter()
        ws = [vx.lime_weights(ex_.lime[KEY], ex_.codec[KEY], model.pipeline, orig[f]["row"], s) for s in S["D"]]
        bench.append(time.perf_counter() - t)
        det_ok &= mean_weights(ws) == orig[f]["E"]["D"]
    cand = pd.DataFrame(rows)
    rn.atomic_write_csv_gz(run / "def1_candidates.csv.gz", cand.to_dict("records"))
    rn.atomic_write_csv_gz(run / "def1_fidelity.csv.gz", fid)
    bands = [{"flow": f, **{f"B_{k}": v for k, v in o["bandB"].items()}, **{f"C_{k}": v for k, v in o["bandC"].items()}} for f, o in orig.items()]
    rn.atomic_write_csv_gz(run / "def1_bands.csv.gz", bands)
    status = {"state": "complete" if det_ok else "failed_determinism", "candidates": int(len(cand)), "defended_d8": int(cand["defended_d8"].sum()),
              "defended_success": int(cand["defended_success"].sum()), "phase2_new_lime_calls": len(tm.seconds),
              "benchmark_seconds_per_ED_single_process": bench, "benchmark_median_seconds_per_ED": float(np.median(bench)),
              "benchmark_ED_equals_cached": bool(det_ok), "phase1": [json.loads(p.read_text(encoding="utf-8")) for p in shard_status],
              "cache_entries_total": len(ex_.cache.entries), "model_sha256_after_run": fm.file_sha256(fm.model_path(*VARIANT)),
              "official_test_used": False}
    rn.atomic_write_text(run / "status.json", rn.dumps(status))
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phase1", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--phase2", default=None)
    a = ap.parse_args()
    if a.init or a.smoke:
        run = init_run(a.smoke)
        print(run)
        if a.smoke:
            print(phase1(run, 0, 1))
            print(json.dumps(phase2(run), indent=1, default=str))
    elif a.phase1:
        print(phase1(Path(a.phase1), a.shard, a.of))
    elif a.phase2:
        print(json.dumps(phase2(Path(a.phase2)), indent=1, default=str))


if __name__ == "__main__":
    main()
