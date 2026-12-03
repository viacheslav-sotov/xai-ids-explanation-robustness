"""Post-hoc, descriptive capture-day composition of the P1 official-test rows (approved Nov 20, 2026, Part B).

    python experiments/run_guarded.py experiments/unsw_p1_day_composition.py

Uses ONLY the stored P1 row-level outputs (rowlevel/feature_vectors.csv.gz and predictions.csv.gz, verified against the
P1 manifest hashes) and the raw records UNSW-NB15_1..4.csv mapped exactly as in P2 (mapping check passed 100% on
75,087 linked training rows). The official test file is not reopened (guard active). Nothing is fitted or tuned.

Matching: the WS1b link key (19 features + dur rounded to 6 decimals). A P1 row is
  unique      if it matches exactly one raw record,
  multiple    if it matches several raw records,
  unmatched   if it matches none.
Its capture day is assignable when all matching raw records lie in the same capture period (Jan 22-23 or Feb 18);
otherwise it is day-ambiguous. Reliability gate: on the uniquely matched rows, every one of the 42 features, the
label and the category must agree on >= 99.9% of rows (same rule as P2); otherwise the day composition is not
reported. False positives (normal rows predicted attack at 0.5) are then counted per assignable day for each model.
Output: results/v3_validation/p1_day_composition/day_composition.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import unsw_p2_chrono as p2  # noqa: E402  (raw loader and link key definition)
from src.unsw import v3_data as vd  # noqa: E402

P1 = ROOT / "results" / "v3_official_test" / "official_20261120_110058"
OUT = ROOT / "results" / "v3_validation" / "p1_day_composition"


def keyed(df: pd.DataFrame) -> np.ndarray:
    k = pd.DataFrame({c: df[c] for c in p2.LINK_KEY if c != "dur6"})
    k["dur6"] = df["dur"].astype("float64").round(6)
    for c in p2.LINK_KEY:
        k[c] = k[c].astype(str).str.strip() if c in p2.CATEGORICAL else pd.to_numeric(k[c], errors="coerce").astype("float64")
    return pd.util.hash_pandas_object(k[p2.LINK_KEY], index=False).to_numpy()


def main() -> None:
    man = json.loads((P1 / "manifest.json").read_text(encoding="utf-8"))
    for n, h in man["rowlevel_sha256"].items():
        if p2.sha256_file(P1 / "rowlevel" / n) != h:
            raise SystemExit(f"{n} does not match the P1 manifest")
    fv = pd.read_csv(P1 / "rowlevel" / "feature_vectors.csv.gz")
    pr = pd.read_csv(P1 / "rowlevel" / "predictions.csv.gz")
    if len(fv) != len(pr) or not (fv["label"].to_numpy() == pr["label"].to_numpy()).all():
        raise SystemExit("row-level files are not aligned")
    feats = vd.feature_order()
    part = vd.load_official_train()
    raw = p2.load_raw(part[feats].dtypes, feats)
    st = np.sort(raw["Stime"].unique())
    g = np.diff(st)
    cut = st[np.argmax(g)] + g[np.argmax(g)] / 2
    raw["day"] = np.where(raw["Stime"] < cut, "Jan22", "Feb18")
    rk, pk = keyed(raw), keyed(fv)
    r = pd.DataFrame({"k": rk, "day": raw["day"].to_numpy(), "pos": np.arange(len(raw))})
    agg = r.groupby("k").agg(n=("pos", "size"), days=("day", lambda x: "+".join(sorted(set(x)))), first=("pos", "first"))
    m = agg.reindex(pk)
    n = m["n"].fillna(0).astype(int).to_numpy()
    days = m["days"].fillna("none").to_numpy()
    status = np.where(n == 0, "unmatched", np.where(n == 1, "unique", "multiple"))
    # reliability gate on unique matches
    u = np.where(n == 1)[0]
    R = raw.iloc[m["first"].to_numpy()[u].astype(int)].reset_index(drop=True)
    F = fv.iloc[u].reset_index(drop=True)
    agree = {}
    for c in feats + ["label", "attack_cat"]:
        if c in p2.CATEGORICAL or c == "attack_cat":
            a = F[c].astype(str).str.strip().replace({"Backdoors": "Backdoor"}).to_numpy() == R[c].astype(str).to_numpy()
        else:
            a = np.isclose(F[c].astype("float64").to_numpy(), R[c].astype("float64").to_numpy(), rtol=1e-6, atol=1e-6)
        agree[c] = round(float(a.mean()), 6) if len(a) else None
    reliable = len(u) > 0 and all(v is not None and v >= 0.999 for v in agree.values())
    out = {"label": "post-hoc descriptive check; not predeclared; no causal interpretation",
           "p1_run": P1.name, "p1_rowlevel_hashes_verified": True, "official_test_file_opened": False,
           "raw_sha256": {p.name: p2.sha256_file(p) for p in p2.RAW_FILES}, "rows": int(len(fv)),
           "match_status": {k: int(v) for k, v in pd.Series(status).value_counts().items()},
           "unique_match_agreement": agree, "reliable": reliable,
           "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if reliable:
        day = np.where(status == "unmatched", "unmatched", np.where(np.isin(days, ["Jan22", "Feb18"]), days, "ambiguous (both days)"))
        y = fv["label"].to_numpy()
        comp = pd.crosstab(day, y).rename(columns={0: "normal", 1: "attack"})
        out["day_composition"] = {d: {k: int(v) for k, v in row.items()} for d, row in comp.iterrows()}
        out["day_composition_by_status"] = {f"{s}|{d}": int(c) for (s, d), c in pd.Series(list(zip(status, day))).value_counts().items()}
        cats = pd.crosstab(day, fv["attack_cat"])
        out["categories_by_day"] = {d: {k: int(v) for k, v in row.items() if v} for d, row in cats.iterrows()}
        fp = {}
        for col in [c for c in pr.columns if c.startswith("pred__")]:
            k = col[6:]
            fp[k] = {}
            for d in sorted(set(day)):
                msk = (day == d) & (y == 0)
                f = int(pr[col].to_numpy()[msk].sum())
                fp[k][d] = {"normals": int(msk.sum()), "false_positives": f, "fpr": round(f / msk.sum(), 4) if msk.sum() else None}
        out["false_positives_by_day"] = fp
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "day_composition.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
