"""P3: synthetic packet-level feature-consistency check with Argus (docs/validation_protocols_v1.md, P3 + C-P3).

    python experiments/unsw_p3_argus.py smoke    --out <dir>      # byte-accounting convention, field names
    python experiments/unsw_p3_argus.py generate --out <dir>      # 24 base flows + 216 edited flows -> measured.csv

Runs on Linux with Argus 3.0.8.2 (argus, ra) and Scapy. No UNSW-NB15 data is read and nothing is sent on a network:
pcaps are written offline and read back by argus -r. The comparison with the physical_v1 repair runs separately
(experiments/unsw_p3_argus_compare.py), with the repository's unchanged repair().

The design functions (base_flows, packet specs, edits, rounding, padding) are pure Python so that they can be
tested without Scapy or Argus.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

PROTOCOLS = ("tcp", "udp")
SPKTS_LEVELS = (10, 20, 40)
PAYLOADS = {"small": 100, "large": 1000}
TIMINGS = ("regular", "jittered")
TTLS = (254, 62)
DEST_PAYLOAD = 200
TCP_CONTROL_SRC = 4                 # SYN, handshake ACK, FIN-ACK, final ACK
GAP = 0.010                         # regular source data gap (s)
JITTER_RANGE = (0.005, 0.015)
JITTER_SEED_BASE = 9300
EDITS = ("B1", "B5", "B10", "B25", "P10a", "P25a", "P10i", "P25i", "C10")
EDIT_SPEC = {"B1": ("sbytes", 0.01, None), "B5": ("sbytes", 0.05, None), "B10": ("sbytes", 0.10, None),
             "B25": ("sbytes", 0.25, None), "P10a": ("spkts", 0.10, "append"), "P25a": ("spkts", 0.25, "append"),
             "P10i": ("spkts", 0.10, "insert"), "P25i": ("spkts", 0.25, "insert"), "C10": ("both", 0.10, "insert")}
HDR = {"eth": 14, "ip": 20, "tcp": 20, "udp": 8}
MAX_IP_LEN = 1500
RA_FIELDS = ["proto", "saddr", "sport", "daddr", "dport", "sbytes", "dbytes", "spkts", "dpkts", "dur", "sload", "dload",
             "smeansz", "dmeansz", "sintpkt", "dintpkt", "sjit", "djit", "sttl", "dttl", "tcprtt", "synack", "ackdat",
             "sappbytes", "dappbytes", "rate", "srate"]
ARGUS_FLAGS = ["-X", "-A", "-J", "-R", "-Z", "-S", "3600"]
RA_FLAGS = ["-n", "-p", "6", "-c", ","]


# ---------------------------------------------------------------------------------------------- design
def base_flows() -> list[dict]:
    """The fixed balanced 24-flow subset: protocol + payload + timing + TTL = 0 (mod 2), all three spkts levels."""
    flows = []
    for spkts in SPKTS_LEVELS:
        for p, proto in enumerate(PROTOCOLS):
            for l, payload in enumerate(PAYLOADS):
                for t, timing in enumerate(TIMINGS):
                    for s, ttl in enumerate(TTLS):
                        if (p + l + t + s) % 2 == 0:
                            flows.append({"proto": proto, "spkts": spkts, "payload": payload, "payload_bytes": PAYLOADS[payload],
                                          "timing": timing, "ttl": ttl})
    for i, f in enumerate(flows):
        f["index"] = i
        f["data_pkts"] = f["spkts"] - (TCP_CONTROL_SRC if f["proto"] == "tcp" else 0)
    return flows


def py_round(x: float) -> int:
    """The physical_v1 lattice rounding: Python round (half to even)."""
    return int(round(x))


def target(base_value: float, r: float) -> int:
    t = py_round(base_value * (1 + r))
    if t - base_value < 1:
        raise ValueError(f"edit of {r:.0%} on {base_value} rounds to no change")
    return t


def pad_distribution(delta: int, k: int) -> list[int]:
    """Spread delta bytes over k data packets: floor(delta/k) each, +1 for the first delta mod k."""
    q, rem = divmod(int(delta), k)
    return [q + (1 if i < rem else 0) for i in range(k)]


def insert_order(n_gaps: int) -> list[int]:
    """Middle gap first, then alternating outward."""
    mid = (n_gaps - 1) // 2
    order, step = [mid], 1
    while len(order) < n_gaps:
        for g in (mid + step, mid - step):
            if 0 <= g < n_gaps and len(order) < n_gaps:
                order.append(g)
        step += 1
    return order


def data_gaps(flow: dict) -> list[float]:
    k = flow["data_pkts"]
    if flow["timing"] == "regular":
        return [GAP] * (k - 1)
    rng = np.random.default_rng(JITTER_SEED_BASE + flow["index"])
    return [float(g) for g in rng.uniform(*JITTER_RANGE, size=k - 1)]


@dataclass
class Pkt:
    t: float
    src: bool                 # True: source -> destination
    kind: str                 # syn, synack, ack, data, resp, fin, finack, lastack, min
    payload: int = 0


def frame_len(proto: str, payload: int) -> int:
    return HDR["eth"] + HDR["ip"] + HDR[proto] + payload


def build_specs(flow: dict, pads: list[int] | None = None, add: int = 0, mode: str | None = None) -> list[Pkt]:
    """Packet list (time-ordered) for a base flow, optionally with padding per data packet and `add` minimal packets."""
    k, proto = flow["data_pkts"], flow["proto"]
    gaps = data_gaps(flow)
    pads = pads or [0] * k
    t0 = 0.0
    pk: list[Pkt] = []
    if proto == "tcp":
        pk += [Pkt(t0, True, "syn"), Pkt(t0 + 0.020, False, "synack"), Pkt(t0 + 0.025, True, "ack")]
        first = t0 + 0.035
    else:
        first = t0
    times = [first]
    for g in gaps:
        times.append(times[-1] + g)
    for i, ti in enumerate(times):
        pk.append(Pkt(ti, True, "data", flow["payload_bytes"] + pads[i]))
        if i % 2 == 1 or (i == k - 1 and k % 2 == 1):
            pk.append(Pkt(ti + 0.002, False, "resp", DEST_PAYLOAD))
    shift = 0.0
    if add:
        if mode == "insert":
            if add > len(gaps):
                raise ValueError("more inserted packets than gaps")
            for g in insert_order(len(gaps))[:add]:
                pk.append(Pkt(times[g] + gaps[g] / 2, True, "min"))
        elif mode == "append":
            last = times[-1]
            for j in range(1, add + 1):
                pk.append(Pkt(last + j * GAP, True, "min"))
            shift = add * GAP
        else:
            raise ValueError(mode)
    if proto == "tcp":
        tf = times[-1] + 0.010 + shift
        pk += [Pkt(tf, True, "fin"), Pkt(tf + 0.002, False, "finack"), Pkt(tf + 0.004, True, "lastack")]
    pk.sort(key=lambda p: (p.t, not p.src))
    return pk


def spec_counts(flow: dict, pk: list[Pkt]) -> dict:
    proto = flow["proto"]
    s = [p for p in pk if p.src]
    d = [p for p in pk if not p.src]
    return {"spkts": len(s), "dpkts": len(d), "sbytes_frame": sum(frame_len(proto, p.payload) for p in s),
            "sbytes_ip": sum(frame_len(proto, p.payload) - HDR["eth"] for p in s), "sappbytes": sum(p.payload for p in s),
            "dur": max(p.t for p in pk) - min(p.t for p in pk)}


def min_packet_bytes(proto: str, convention: str) -> int:
    return frame_len(proto, 0) - (HDR["eth"] if convention == "ip" else 0)


def edit_plan(flow: dict, edit: str, base_sbytes: int, convention: str) -> dict:
    """The physical_v1 targets and their packet-level realization, from the Argus-measured base sbytes."""
    feat, r, mode = EDIT_SPEC[edit]
    plan = {"edit": edit, "r": r, "mode": mode, "add": 0, "pad_total": 0,
            "sbytes_target": base_sbytes, "spkts_target": flow["spkts"]}
    if feat in ("spkts", "both"):
        plan["spkts_target"] = target(flow["spkts"], r)
        plan["add"] = plan["spkts_target"] - flow["spkts"]
    if feat in ("sbytes", "both"):
        plan["sbytes_target"] = target(base_sbytes, r)
        delta = plan["sbytes_target"] - base_sbytes
        if feat == "both":
            delta = max(0, delta - plan["add"] * min_packet_bytes(flow["proto"], convention))
        plan["pad_total"] = delta
    plan["pads"] = pad_distribution(plan["pad_total"], flow["data_pkts"])
    plan["mode"] = mode
    return plan


# ---------------------------------------------------------------------------------------------- pcap + argus
def write_pcap(flow: dict, pk: list[Pkt], path: Path, sport: int) -> None:
    from scapy.all import Ether, IP, TCP, UDP, Raw, wrpcap  # noqa: N811
    c, s = "10.0.0.1", "10.0.1.1"
    base_t = 1_700_000_000.0 + 10.0 * sport
    dport = 8080 if flow["proto"] == "tcp" else 5000
    cseq, sseq = 1000, 5000
    out = []
    for p in pk:
        eth = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") if p.src else Ether(src="02:00:00:00:00:02", dst="02:00:00:00:00:01")
        ip = IP(src=c, dst=s, ttl=flow["ttl"]) if p.src else IP(src=s, dst=c, ttl=64)
        body = Raw(b"x" * p.payload) if p.payload else None
        if flow["proto"] == "udp":
            l4 = UDP(sport=sport, dport=dport) if p.src else UDP(sport=dport, dport=sport)
        else:
            if p.kind == "syn":
                l4 = TCP(sport=sport, dport=dport, flags="S", seq=cseq); cseq += 1
            elif p.kind == "synack":
                l4 = TCP(sport=dport, dport=sport, flags="SA", seq=sseq, ack=cseq); sseq += 1
            elif p.kind in ("ack", "min", "lastack"):
                l4 = TCP(sport=sport, dport=dport, flags="A", seq=cseq, ack=sseq)
            elif p.kind == "data":
                l4 = TCP(sport=sport, dport=dport, flags="PA", seq=cseq, ack=sseq); cseq += p.payload
            elif p.kind == "resp":
                l4 = TCP(sport=dport, dport=sport, flags="PA", seq=sseq, ack=cseq); sseq += p.payload
            elif p.kind == "fin":
                l4 = TCP(sport=sport, dport=dport, flags="FA", seq=cseq, ack=sseq); cseq += 1
            elif p.kind == "finack":
                l4 = TCP(sport=dport, dport=sport, flags="FA", seq=sseq, ack=cseq); sseq += 1
            else:
                raise ValueError(p.kind)
        pkt = eth / ip / l4 / body if body is not None else eth / ip / l4
        pkt.time = base_t + p.t
        out.append(pkt)
    wrpcap(str(path), out)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def argus_measure(pcap: Path) -> dict:
    ar = pcap.with_suffix(".argus")
    subprocess.run(["argus", *ARGUS_FLAGS, "-r", str(pcap), "-w", str(ar)], check=True, capture_output=True)
    res = subprocess.run(["ra", "-r", str(ar), *RA_FLAGS, "-s", *RA_FIELDS, "-", "tcp", "or", "udp"],
                         check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(res.stdout.strip().splitlines()))
    if len(rows) != 1:
        raise RuntimeError(f"{pcap.name}: expected one flow record, got {len(rows)}")
    ar.unlink()
    return rows[0]


def tool_versions() -> dict:
    v = subprocess.run(["argus", "-h"], capture_output=True, text=True)
    first = next((l for l in (v.stdout + v.stderr).splitlines() if "Version" in l), "")
    import scapy
    return {"argus": first.strip(), "ra": shutil.which("ra"), "scapy": scapy.__version__, "python": sys.version.split()[0]}


# ---------------------------------------------------------------------------------------------- phases
SMOKE_FLOW = {"proto": "tcp", "spkts": 10, "payload": "small", "payload_bytes": 100, "timing": "regular", "ttl": 254, "index": 999,
              "data_pkts": 6}


def phase_smoke(out: Path) -> dict:
    """One extra TCP and one UDP flow (not among the 24): decide whether SrcBytes counts frames or IP bytes."""
    out.mkdir(parents=True, exist_ok=True)
    res = {"tools": tool_versions(), "argus_flags": ARGUS_FLAGS, "ra_fields": RA_FIELDS, "flows": {}}
    for proto in ("tcp", "udp"):
        f = dict(SMOKE_FLOW, proto=proto, data_pkts=10 - (TCP_CONTROL_SRC if proto == "tcp" else 0))
        pk = build_specs(f)
        p = out / f"smoke_{proto}.pcap"
        write_pcap(f, pk, p, sport=39000 + (proto == "udp"))
        m = argus_measure(p)
        c = spec_counts(f, pk)
        res["flows"][proto] = {"measured": m, "expected": c, "pcap_sha256": sha256(p)}
    conv = set()
    for proto, r in res["flows"].items():
        sb = int(r["measured"]["SrcBytes"])
        conv.add("frame" if sb == r["expected"]["sbytes_frame"] else "ip" if sb == r["expected"]["sbytes_ip"] else "other")
    if len(conv) != 1 or "other" in conv:
        raise SystemExit(f"byte accounting not determined: {conv}")
    res["byte_convention"] = conv.pop()
    res["field_names_present"] = sorted(res["flows"]["tcp"]["measured"].keys())
    (out / "smoke.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def phase_generate(out: Path, smoke: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    conv = smoke["byte_convention"]
    flows = base_flows()
    bf = out / "base_flows.json"
    bf.write_text(json.dumps(flows, indent=1), encoding="utf-8")
    manifest = {"protocol": "docs/validation_protocols_v1.md P3 + C-P3", "tools": tool_versions(), "argus_flags": ARGUS_FLAGS,
                "ra_flags": RA_FLAGS, "ra_fields": RA_FIELDS, "byte_convention": conv,
                "smoke_sha256": sha256(out.parent / "smoke" / "smoke.json") if (out.parent / "smoke" / "smoke.json").exists() else None,
                "base_flows_sha256": sha256(bf), "pcaps": {}}
    pdir = out / "pcaps"
    pdir.mkdir(exist_ok=True)
    rows = []
    sport = 40000
    for f in flows:
        pk = build_specs(f)
        p = pdir / f"f{f['index']:02d}_base.pcap"
        write_pcap(f, pk, p, sport)
        m = argus_measure(p)
        exp = spec_counts(f, pk)
        manifest["pcaps"][p.name] = sha256(p)
        base_sbytes = int(m["SrcBytes"])
        if base_sbytes != exp["sbytes_" + conv] or int(m["SrcPkts"]) != f["spkts"]:
            raise SystemExit(f"base flow {f['index']}: Argus counts differ from the construction")
        rows.append({"flow": f["index"], "edit": "base", **{k: f[k] for k in ("proto", "spkts", "payload", "timing", "ttl")},
                     "add": 0, "pad_total": 0, "sbytes_target": base_sbytes, "spkts_target": f["spkts"],
                     "spec_dur": exp["dur"], **m})
        for e in EDITS:
            plan = edit_plan(f, e, base_sbytes, conv)
            pk_e = build_specs(f, plan["pads"], plan["add"], plan["mode"])
            if max(frame_len(f["proto"], q.payload) - HDR["eth"] for q in pk_e) > MAX_IP_LEN:
                raise SystemExit("padded packet exceeds 1500 bytes at IP level")
            sport += 1
            pe = pdir / f"f{f['index']:02d}_{e}.pcap"
            write_pcap(f, pk_e, pe, sport)
            me = argus_measure(pe)
            manifest["pcaps"][pe.name] = sha256(pe)
            rows.append({"flow": f["index"], "edit": e, **{k: f[k] for k in ("proto", "spkts", "payload", "timing", "ttl")},
                         "add": plan["add"], "pad_total": plan["pad_total"], "sbytes_target": plan["sbytes_target"],
                         "spkts_target": plan["spkts_target"], "spec_dur": spec_counts(f, pk_e)["dur"], **me})
        sport += 1
    meas = out / "measured.csv"
    with open(meas, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    manifest["measured_sha256"] = sha256(meas)
    manifest["n_rows"] = len(rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "measured_sha256": manifest["measured_sha256"], "convention": conv}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["smoke", "generate"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.phase == "smoke":
        print(json.dumps(phase_smoke(out / "smoke"), indent=1)[:3000])
    else:
        smoke = json.loads((out / "smoke" / "smoke.json").read_text(encoding="utf-8"))
        phase_generate(out / "run", smoke)


if __name__ == "__main__":
    main()
