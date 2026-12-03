"""Independent read-only audit of a DEF-2 draw (parts.json). Rebuilds the pools with the runner's own code,
checks sizes, disjointness, exclusions, stratification and determinism. Writes nothing into the run folder."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

root, run = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from experiments import unsw_v3_def2 as d2  # noqa: E402
from src.unsw import v3_data as vd, v3_explain as vx  # noqa: E402

raw = (run / "parts.json").read_bytes()
out = {"parts_sha256_file": (run / "parts.sha256").read_text().strip(),
       "parts_sha256_recomputed": hashlib.sha256(raw).hexdigest()}
out["sha_match"] = out["parts_sha256_file"] == out["parts_sha256_recomputed"]
P = json.loads(raw)
out["runner_sha_recorded"] = P["runner_sha256"]
out["runner_sha_now"] = hashlib.sha256((root / "experiments" / "unsw_v3_def2.py").read_bytes()).hexdigest()
out["draw_seed"], out["plan"], out["meta_near_X"] = P["draw_seed"], P["plan"], P["meta"]["near_X_rows_excluded"]
out["official_test_used"], out["scores_computed"] = P["official_test_used"], P["scores_computed"]

protocol, v3, df, split, sample = d2.load_context()
from experiments import unsw_nested_cv as ncv  # noqa: E402
from src.unsw import v3_final_models as fm  # noqa: E402
train_X = ncv.load_v3_train(protocol)["X"]
codecs = {m: vx.Codec(train_X, fm.load_final_model(m, "full42").features) for m in d2.MODELS}
pools, meta = d2.pools(df, split, sample, v3, train_X)
scan = json.loads((root / "results" / "v3_prep" / "def2_encoding_scan" / "encoding_scan.json").read_text(encoding="utf-8"))
first = json.loads((root / "results" / "v3_runs_def2" / "def2_20261120_055101" / "parts.json").read_text(encoding="utf-8"))
out["meta_unencodable_matches_recomputed"] = P["meta"]["unencodable_excluded"] == json.loads(json.dumps(meta["unencodable_excluded"]))
out["meta_unencodable_matches_scan"] = all(P["meta"]["unencodable_excluded"][k]["ids"] == [e["id"] for e in v["excluded"]]
                                           for k, v in scan["pools"].items())
out["unencodable_excluded"] = {k: v["ids"] for k, v in P["meta"]["unencodable_excluded"].items()}
x_ids = set(meta["x_ids"])
feats = vd.feature_order()
other = [f for f in feats if f not in d2.PHYSICAL_V1_TOUCHED]
X = df.set_index("id")
x_other = {vx.vector_key(r, other) for _, r in X.loc[sorted(x_ids), feats].iterrows()}
x_full = {vx.vector_key(r, feats) for _, r in X.loc[sorted(x_ids), feats].iterrows()}
val_ids = set(split["info"]["id"].to_numpy()[split["validation"]])
train_hashes = set(split["info"]["hash"].to_numpy()[split["train"]])
info = split["info"].set_index("id")

checks, strat = {}, {}
for key, parts in P["parts"].items():
    m, g = key.split("|")
    pool = pools[(m, g)]
    t = d2.tier(len(pool))
    sizes = {n: len(parts[n]["ids"]) for n in ("c_fit", "c_cal", "v")}
    ids = {n: set(parts[n]["ids"]) for n in parts}
    vec = {n: set(parts[n]["vector_sha256"]) for n in parts}
    allid = set().union(*ids.values())
    rows = info.loc[sorted(allid)]
    c = {
        "pool_matches_plan": len(pool) == P["plan"][key]["pool"],
        "sizes_100_199_200": sizes == {"c_fit": 100, "c_cal": 199, "v": 200} and t["tier"] == "full",
        "no_duplicate_ids_in_parts": sum(len(i) for i in ids.values()) == len(allid),
        "ids_disjoint": all(not (ids[a] & ids[b]) for a, b in (("c_fit", "c_cal"), ("c_fit", "v"), ("c_cal", "v"))),
        "vectors_disjoint": all(not (vec[a] & vec[b]) for a, b in (("c_fit", "c_cal"), ("c_fit", "v"), ("c_cal", "v"))),
        "vector_hashes_recomputed": all(vx.vector_key(X.loc[i, feats], feats) == v
                                        for n in parts for i, v in zip(parts[n]["ids"], parts[n]["vector_sha256"])),
        "all_in_validation": allid <= val_ids,
        "all_in_pool": allid <= set(pool["id"]),
        "label_correct": bool((rows["label"] == (1 if g == "A" else 0)).all()),
        "one_per_group": rows["group_id"].nunique() == len(allid),
        "no_X_ids": not (allid & x_ids),
        "no_X_groups": not set(rows["group_id"]) & set(info.loc[sorted(x_ids), "group_id"]),
        "no_X_full_vectors": not (set().union(*vec.values()) & x_full),
        "no_near_X_vectors": not any(vx.vector_key(X.loc[i, feats], other) in x_other for i in allid),
        "no_train_hash": not set(rows["hash"]) & train_hashes,
        "all_screenable": bool(d2.screenable_mask(codecs[m], X.loc[sorted(allid), feats]).all()),
        "none_of_excluded_unencodable": not (allid & set(P["meta"]["unencodable_excluded"][key]["ids"])),
        "audit_A9_recorded_true": P["audit"].get(f"{key}:A-9_screenable") is True,
    }
    out.setdefault("identical_to_first_draw", {})[key] = all(first["parts"][key][n]["ids"] == parts[n]["ids"] for n in parts)
    rng = np.random.default_rng(d2.DRAW_SEED)
    again = d2.draw_parts(pool, (t["c_fit"], t["c_cal"], t["v"]), rng, stratify=(g == "A"))
    c["deterministic_redraw_identical"] = all(list(again[n]["id"]) == parts[n]["ids"] for n in parts)
    checks[key] = c
    poolcat = pool["attack_cat"].value_counts().sort_index()
    strat[key] = {"pool_by_category": poolcat.to_dict(), **{n: parts[n]["by_category"] for n in parts}}
    if g == "A":
        left = pool.copy()
        exp = {}
        for n in ("c_fit", "c_cal", "v"):
            exp[n] = {k: v for k, v in d2.allocate(len(parts[n]["ids"]), left.groupby("attack_cat").size().to_dict()).items() if v}
            left = left[~left["id"].isin(parts[n]["ids"])]
        c["category_allocation_matches_largest_remainder"] = all(exp[n] == {k: v for k, v in parts[n]["by_category"].items() if v}
                                                                for n in parts)
    else:
        allp = pool["is_tcp"].mean()
        strat[key]["N_tcp_share_pool_vs_drawn"] = [round(float(allp), 4),
                                                   round(float(pool[pool["id"].isin(allid)]["is_tcp"].mean()), 4)]

# cross-model overlap (informational: each model has its own pool, overlap across models is allowed)
out["checks"] = checks
out["all_checks_pass"] = all(all(c.values()) for c in checks.values()) and out["meta_unencodable_matches_recomputed"] and out["meta_unencodable_matches_scan"] and out["sha_match"] and out["runner_sha_recorded"] == out["runner_sha_now"]
out["stratification"] = strat
out["near_X_rows_excluded_recomputed"] = meta["near_X_rows_excluded"]
print(json.dumps(out, indent=1, default=str))
