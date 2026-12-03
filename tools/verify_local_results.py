"""Check run outputs kept outside Git against the committed SHA-256 file manifests.

    python tools/verify_local_results.py            (from the repository root)
    python tools/verify_local_results.py --quick    (sizes only, no hashing)

Read-only. For every file listed in a run manifest, it reports the file as:
  ok        present, and its size and SHA-256 match;
  redacted  present as published: absolute personal paths were replaced by placeholders, and the original file's
            hash matches the manifest (see results/public_release_redactions.json);
  eol       present and identical except for line endings (CRLF versus LF). This happens for a few small
            tracked logs and JSON files that were written with Windows line endings: Git stores them with LF,
            and a checkout may convert them, while the manifests hash the original bytes;
  missing   not present (expected in a fresh clone: large outputs are not in Git);
  MISMATCH  present, but its content differs.
Exits 1 if any file is a MISMATCH, otherwise 0.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# committed file manifests (paths relative to the repository root)
MANIFESTS = [
    "results/v3_runs_g4/g4_primary_file_manifest.json",
    "results/v3_runs_g4/g4_secondary_file_manifest.json",
    "results/v3_runs_g2/g2_file_manifest.json",
    "results/v3_runs_def1/def1_file_manifest.json",
    "results/v3_runs_def2_adaptive/d2a_file_manifest.json",
    "results/v3_runs_disc1/disc1_file_manifest.json",
    "results/v3_runs_g1/g1_primary_file_manifest.json",
    "results/v3_runs_e0b/e0b_file_manifest.json",
    "results/v3_runs_def2u/d2u_file_manifest.json",
    "results/v3_runs_e0/analysis_budgetA/run_file_manifest.json",
    "results/local_only_smoke_file_manifest.json",
    "results/public_release_excluded_manifest.json",
]
REDACTIONS = ROOT / "results" / "public_release_redactions.json"


def entries(rel):
    """Yield (path relative to the repository root, {'bytes', 'sha256'}) for one manifest."""
    d = json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
    if rel.endswith("run_file_manifest.json"):          # E0 Budget A: {run_dir: {file: entry}}
        for run, files in d.items():
            for name, e in files.items():
                yield f"results/v3_runs_e0/{run}/{name}", e
        return
    if rel.endswith(("local_only_smoke_file_manifest.json", "public_release_excluded_manifest.json")):
        base = ""
    elif rel.endswith("e0b_file_manifest.json"):
        base = "results/v3_runs_e0b/"
    elif rel.endswith("d2u_file_manifest.json"):
        base = "results/v3_runs_def2u/"
    else:
        base = (d.get("run") or d["run_dir"]) + "/"
    files = d["files"] if isinstance(d.get("files"), dict) else d["entries"]
    for name, e in files.items():
        yield base + name, e


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same_except_line_endings(path, expected_sha):
    """True if the file matches the manifest hash after converting its line endings to LF or to CRLF."""
    if path.stat().st_size > 64 << 20:          # line-ending differences only concern small text files
        return False
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return expected_sha in (hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="compare sizes only")
    args = ap.parse_args()
    redactions = json.loads(REDACTIONS.read_text(encoding="utf-8"))["files"] if REDACTIONS.is_file() else {}
    bad = 0
    for rel in MANIFESTS:
        n = ok = red = eol = missing = mismatch = 0
        for path, e in entries(rel):
            n += 1
            p = ROOT / path
            if not p.is_file():
                missing += 1
                continue
            if p.stat().st_size == e["bytes"] and (args.quick or sha256(p) == e["sha256"]):
                ok += 1
            elif path in redactions and e["sha256"] in (redactions[path]["original_sha256"],
                                                         redactions[path].get("original_sha256_crlf")) \
                    and sha256(p) == redactions[path]["public_sha256"]:
                red += 1
            elif same_except_line_endings(p, e["sha256"]):
                eol += 1
            else:
                mismatch += 1
                print(f"MISMATCH {path}")
        bad += mismatch
        print(f"{rel}: {n} listed, {ok} ok, {red} redacted, {eol} eol, {missing} missing, {mismatch} mismatch")
    print("\nRESULT:", "FAIL" if bad else "no mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
