# usage: python experiments/unsw_p3_argus_audit.py <run dir with measured.csv> <dir with comparison.csv and summary.json>
"""Independent audit of the P3 comparison: re-derive predictions from the documented physical_v1 formulas
(own code), re-check agreement, re-count the summary, and check hashes."""
import csv, json, hashlib, sys
from collections import defaultdict
run = sys.argv[1]; up = sys.argv[2]
H = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = json.load(open(f"{run}/manifest.json")); summ = json.load(open(f"{up}/summary.json"))
out = {"measured_hash_ok": H(f"{run}/measured.csv") == man["measured_sha256"] == summ["measured_sha256"],
       "comparison_hash_ok": H(f"{up}/comparison.csv") == summ["comparison_sha256"]}
rows = list(csv.DictReader(open(f"{run}/measured.csv")))
M = lambda r: {"sbytes": float(r["SrcBytes"]), "spkts": float(r["SrcPkts"]), "dbytes": float(r["DstBytes"]), "dpkts": float(r["DstPkts"]),
               "dur": float(r["Dur"]), "smean": float(r["sMeanPktSz"]), "sload": float(r["SrcLoad"]), "sinpkt": float(r["SIntPkt"]),
               "sjit": float(r["SrcJitter"]), "sttl": float(r["sTtl"]), "tcprtt": float(r["TcpRtt"]), "synack": float(r["SynAck"]), "ackdat": float(r["AckDat"])}
base = {r["flow"]: M(r) for r in rows if r["edit"] == "base"}
for b in base.values(): b["rate"] = (b["spkts"] + b["dpkts"] - 1) / b["dur"]
INT = {"sbytes", "dbytes", "spkts", "dpkts", "sttl", "smean"}
def ag(f, p, m): return round(p) == round(m) if f in INT else abs(p - m) <= max(1e-6 * abs(m), 0.5e-6)
cmp = {(r["flow"], r["edit"], r["feature"]): r for r in csv.DictReader(open(f"{up}/comparison.csv"))}
counts = defaultdict(lambda: defaultdict(int)); pred_mismatch = 0; agree_mismatch = 0
for r in rows:
    if r["edit"] == "base": continue
    b = base[r["flow"]]; m = M(r); m["rate"] = (m["spkts"] + m["dpkts"] - 1) / m["dur"]
    sb, sp = float(r["sbytes_target"]), float(r["spkts_target"])
    p = dict(b); p["sbytes"], p["spkts"] = sb, sp
    if sb != b["sbytes"] or sp != b["spkts"]:
        p["smean"] = round(sb / sp); p["sload"] = (sb - p["smean"]) * 8 / b["dur"]
    if sp != b["spkts"]: p["rate"] = (sp + b["dpkts"] - 1) / b["dur"]
    for f in ("sbytes", "spkts", "smean", "rate", "sload", "dur", "sinpkt", "sjit", "tcprtt", "synack", "ackdat", "dpkts", "dbytes", "sttl"):
        c = cmp[(r["flow"], r["edit"], f)]
        if abs(float(c["predicted"]) - p[f]) > 1e-9 * max(1, abs(p[f])): pred_mismatch += 1
        a = ag(f, p[f], m[f])
        if str(a) != c["agree"]: agree_mismatch += 1
        counts[r["edit"]][f] += a
out["prediction_mismatches_vs_repair"] = pred_mismatch
out["agreement_flag_mismatches"] = agree_mismatch
out["summary_recount_matches"] = all(f"{counts[e][f]}/24" == v for e, d in summ["agreement"].items() for f, v in d.items())
out["n_edited"] = sum(1 for r in rows if r["edit"] != "base")
print(json.dumps(out, indent=1))
