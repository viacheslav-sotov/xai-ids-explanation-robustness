"""Read-only numerical-claim check of the paper against the stored results.

    python paper/source/verify_claims.py            (from the repository root)

Checks:
  C1  Table 6 (E0 Budget B, with Budget-A counts) against the E0-B audit (detected flows, candidates under A and B, D8, D11) and the
      Wilson upper bound recomputed;
  C2  Table 9 (DISC-1) against results/v3_runs_disc1/<run>/analysis.json (D8, confirmed, flows, McNemar p, verdicts);
  C3  DEF-2-U statements and Table 12 against results/v3_runs_def2u/<run>/{analysis,evaluation_status,posthoc_diagnostic}.json;
  C4  eight tables carried over from an earlier revision (P1, nested CV, RQ5, G4, E0, P2, DEF-2) have data rows identical
      to the reference copies in checks/carried_over_tables.tex;
  C5  citations and bibliography: every cited key exists, every entry is cited, numbering, abstract length, Section 8;
  C6  selected sentences carry the required numbers;
  C7  for each result section, the supporting report is present and the run's independent audit passed.
Writes nothing; exits 1 if any check fails.
"""
import json
import math
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
C = R / "paper" / "source"
body = (C / "main_body.tex").read_text(encoding="utf-8")
reference = (C / "checks" / "carried_over_tables.tex").read_text(encoding="utf-8")
bib = (C / "bibliography.tex").read_text(encoding="utf-8")
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def wilson_upper(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    return ((p + z * z / (2 * n)) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d / 1 * 1


def table(label):
    i = body.index(label)
    j = body.index(r"\end{tabular}", i)
    k = body.rfind(r"\begin{table", 0, i)
    return body[k:j]


def num(s):
    return int(s.replace(",", ""))


# C1 E0
au = json.loads((R / "results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json").read_text(encoding="utf-8"))["variants"]
names = {"RF full42": "random_forest_full42", "XGB full42": "xgboost_full42", "MLP full42": "mlp_full42",
         "RF no\\_ttl39": "random_forest_no_ttl39", "XGB no\\_ttl39": "xgboost_no_ttl39", "MLP no\\_ttl39": "mlp_no_ttl39",
         "LR full42 (ref.)": "logistic_regression_full42", "LR no\\_ttl39 (ref.)": "logistic_regression_no_ttl39"}
t = table(r"\label{tab:e0b}")
for disp, key in names.items():
    m = re.search(re.escape(disp) + r" & (\d+) & ([\d,]+) & ([\d,]+) & 0 / 0 & ([\d.]+)\\%", t)
    v = au[key]
    ok = bool(m) and num(m.group(1)) == v["flows_detected_audit"] and num(m.group(2)) == v["budget_a_candidates"]["in_A_summary"] \
        and num(m.group(3)) == v["candidates_detected_audit"] and v["d8"] == 0 and v["confirmed_lime_success"] == 0 \
        and (v["d11_successes"] == 0 or (v["d11_successes"] is None and key.startswith(("mlp", "logistic"))))  \
        and abs(float(m.group(4)) - round(100 * wilson_upper(0, v["flows_detected_audit"]), 2)) < 0.006
    check(f"C1 Table 6 {key}", ok, f"{m.groups() if m else None} vs {v['flows_detected_audit']}, {v['budget_a_candidates']['in_A_summary']}, {v['candidates_detected_audit']}")
check("C1 1,169,195 explanations stated", "1,169,195 explanations (1,062,300 LIME and 106,895 TreeSHAP)" in body)

# C2 DISC-1
d = json.loads((R / "results/v3_runs_disc1/disc1_20261124_210015/analysis.json").read_text(encoding="utf-8"))
t = table(r"\label{tab:disc}")
rows = {"T0": r"T0 quartile \(control\)", "T1": r"T1 sttl 254/255 merged", "T4": r"T4 sttl bins equal freq\.", "T2": r"T2 decile \(descr\.\)",
        "T3": r"T3 continuous \(descr\.\)"}
for tr, pat in rows.items():
    m = re.search(pat + r" & (\d+) & (\d+) & (\d+)", t)
    c, f = d["candidates"][tr], d["flows"][tr]
    check(f"C2 Table 9 {tr}", bool(m) and (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (c["d8"], c["confirmed"], f["count"]),
          f"{m.groups() if m else None} vs {c['d8']}, {c['confirmed']}, {f['count']}")
dec = d["decisions"]
check("C2 T1 p and verdict", "0.00049 (supported)" in t and abs(dec["H_cross_T1_vs_T0"]["mcnemar_exact_p"] - 0.00049) < 5e-6 and dec["H_cross_T1_vs_T0"]["verdict"] == "supported")
check("C2 T4 p and verdict", "0.143 (inconclusive)" in t and abs(dec["H_rare_T4_vs_T0"]["mcnemar_exact_p"] - 0.143) < 5e-4 and dec["H_rare_T4_vs_T0"]["verdict"] == "inconclusive")
check("C2 T4 and T3 flows all new", dec["H_rare_T4_vs_T0"]["kept"] == 0 and dec["T3_vs_T0_descriptive"]["kept"] == 0)

# C3 DEF-2-U
run = R / "results/v3_runs_def2u/d2u_20261125_154044"
an = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
st = json.loads((run / "evaluation_status.json").read_text(encoding="utf-8"))
ph = json.loads((run / "posthoc_diagnostic.json").read_text(encoding="utf-8"))
sub = json.loads((run / "substitute.json").read_text(encoding="utf-8"))
au2 = json.loads((run / "audit.json").read_text(encoding="utf-8"))
check("C3 audit ok", au2["ok"] is True)
check("C3 tau' = 1.0", sub["tau"] == 1.0 and r"$\tau'=1.0$" in body)
check("C3 fit maxima 0.304 / 0.125", f"{max(sub['transform_fit']['S1a']):.3f}" == "0.304" and f"{max(sub['transform_fit']['S1b']):.3f}" == "0.125" and "(0.304 and 0.125)" in body)
check("C3 53,460 evaluations, 3.9% flagged", ph["evaluations"] == 53460 and f"{100 * ph['substitute_flag_rate']:.1f}" == "3.9" and "53,460 candidates, of which the substitute flagged 3.9\\%" in body)
check("C3 2,033 unique candidates", st["unique_candidates"] == 2033 and "2,033 unique checkpoint-best candidates" in body)
check("C3 0 D8 / 0 confirmed / 0 success", st["d8_candidates"] == 0 and st["confirmed_candidates"] == 0 and st["transfer_success_candidates"] == 0)
check("C3 primary 0/27, Wilson and CP", an["primary"]["transfer_success_flows"] == 0 and an["primary"]["wilson95"] == [0.0, 0.1246]
      and an["primary"]["clopper_pearson95"] == [0.0, 0.1277] and r"Wilson $[0, 12.5\%]$, Clopper--Pearson $[0, 12.8\%]$" in body)
check("C3 deployed flagged 8", st["deployed_flagged"] == 8 and "flagged only 8 of the 2,033" in body)
check("C3 McNemar vs DEF-2-A 0.016", abs(an["comparisons"]["vs_DEF2A_at_500_equal_candidates_and_LIME"]["mcnemar_exact_p"] - 0.015625) < 1e-12 and "McNemar $p=0.016$" in body)
check("C3 baselines 12/11/6/7", (an["baselines"]["G4_at_100"], an["baselines"]["G2"]["300"], an["baselines"]["DEF2_nonadaptive"], an["baselines"]["DEF2A"]["500"]) == (12, 11, 6, 7))
check("C3 238 of 304, 25 of 33 (post hoc)", ph["g4_d8"]["evaluated_in_def2u_search"] == 238 and ph["g4_d8"]["substitute_flagged_when_evaluated"] == 238
      and "238 of G4's 304 D8 candidates and 25 of DEF-2-A's 33 successes" in body)
check("C3 T' range 1.02-1.13", f"{ph['g4_d8']['substitute_T_quartiles'][0]:.2f}" == "1.02" and f"{ph['g4_d8']['substitute_T_quartiles'][4]:.2f}" == "1.13" and "($T'$ 1.02--1.13)" in body)
check("C3 calibration 2,392 LIME", sub["lime_calls"] == 2392 and "2,392 LIME calls" in body)
t = table(r"\label{tab:defflows}")
check("C3 Table 12 rows", all(x in t for x in ("G4 (seed 11), no defense & 12/27", "G2 (seeds 11/66/77), no defense & 11/27", "DEF-2, non-adaptive (G4 candidates) & 6/27",
                                               "DEF-2, screen-aware attacker & 7/27", "DEF-2, own-substitute attacker & 0/27 & 0--12.5\\%")))

# C4 carried-over tables identical to the reference copies
for lab in (r"\label{tab:p1}", r"\label{tab:ncv}", r"\label{tab:rq5}", r"\label{tab:g4}", r"\label{tab:e0}", r"\label{tab:p2}", r"\label{tab:def2fa}", r"\label{tab:def2rf}"):
    def rows_of(src):
        i = src.index(lab)
        j = src.index(r"\end{tabular}", i)
        return [ln for ln in src[i:j].split("\n") if "&" in ln]
    check(f"C4 {lab} rows identical to reference", rows_of(body) == rows_of(reference))

# C5 citations, bibliography and abstract
keys = re.findall(r"\\bibitem\{([^}]+)\}", bib)
supp = "".join((C / f).read_text(encoding="utf-8") for f in ("supplement_body.tex", "supplement_s6.tex",
                                                              "supplement_s7.tex", "supplement_s8.tex", "tab_design.tex"))
cited_main = [k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", body) for k in grp.split(",")]
cited_all = set(cited_main) | {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", supp) for k in grp.split(",")}
check("C5 every cited key exists (main and supplement)", cited_all <= set(keys), str(sorted(cited_all - set(keys))))
check("C5 every bibliography entry is cited", set(keys) <= cited_all, str(sorted(set(keys) - cited_all)))
check("C5 no self-authored references (Sotov/Ghiday)", not re.search(r"Sotov|Ghiday", bib))
first = []
for k in cited_main:
    if k not in first:
        first.append(k)
check("C5 references numbered in order of first citation", [k for k in first if k in keys] == keys)
check("C5 no empty citations", r"\cite{}" not in body + supp)
abs_ = body.split(r"\textbf{Abstract:}")[1].split(r"\par")[0]
words = len(re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", abs_).replace("--", "-").split())
check("C5 abstract <= 250 words", words <= 250, str(words))
check("C5 Code and Reproducibility section present", r"\section{Code and Reproducibility}" in body)


# C7 support for each result section: report present, run audit passed
SUPPORT = [  # (paper section, report, audit file or None, how the audit records success)
    ("5.1 P1", "docs/p1_official_test_report.md", "results/v3_official_test/official_20261120_110058/audit.json", "metrics_hash_ok"),
    ("5.1 capture periods", "docs/p1_day_composition_report.md", None, None),
    ("5.2 P2", "docs/p2_chrono_report.md", "results/v3_validation/p2_chrono/p2_20261120_113113/audit.json", "metrics_hash_ok"),
    ("5.3 E0 Budget A", "docs/e0_budgetA_report.md", "results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json", "audit_ok"),
    ("5.3 E0 Budget B", "docs/e0b_report.md", "results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json", "audit_ok"),
    ("5.3 SS-1", "docs/ss1_tier0_report.md", None, None),
    ("5.4 RQ5", "docs/rq5_report.md", "results/v3_runs_rq5/rq5_20261123_145352/audit.json", "ok"),
    ("5.5 G1", "docs/g1_primary_report.md", "results/v3_runs_g1/g1_primary_audit.json", "problems_empty"),
    ("5.6 G4", "docs/g4_primary_report.md", "results/v3_runs_g4/g4_primary_20261119_045238_audit.json", "ok"),
    ("5.7 worked example", "docs/g4_harm_example.md", None, None),
    ("5.8 G4 no_ttl39", "docs/g4_secondary_report.md", "results/v3_runs_g4/g4_secondary_20261119_182220_audit.json", "ok"),
    ("5.9 DISC-1", "docs/disc1_report.md", "results/v3_runs_disc1/disc1_20261124_210015/audit.json", "audit_ok"),
    ("5.10 G2", "docs/g2_report.md", "results/v3_runs_g2/g2_20261123_160123/audit.json", "ok"),
    ("3.6 DEF-2 parts", "docs/def2_feasibility_report.md", None, None),
    ("5.11 DEF-2", "docs/def2_results_report.md", "results/v3_runs_def2/def2_20261120_065635/evaluation_audit.json", "thresholds_unchanged_after_evaluation"),
    ("5.12 DEF-1", "docs/def1_report.md", "results/v3_runs_def1/def1_20261123_211856/audit.json", "ok"),
    ("5.13 DEF-2-A", "docs/def2_adaptive_report.md", "results/v3_runs_def2_adaptive/d2a_20261124_000207/audit.json", "ok"),
    ("5.14 DEF-2-U", "docs/def2u_report.md", "results/v3_runs_def2u/d2u_20261125_154044/audit.json", "ok"),
    ("5.15 P3", "docs/p3_argus_report.md", "results/v3_validation/p3_argus/p3_20261120_101821/run/audit.json", "measured_hash_ok"),
    ("S4 transfer check", "docs/g4_transfer_flow74771.md", None, None),
    ("S4 category table", "docs/category_results_report.md", None, None),
]
for sec, rep, aud, key in SUPPORT:
    ok = (R / rep).is_file()
    if aud:
        a = json.loads((R / aud).read_text(encoding="utf-8-sig"))
        ok = ok and (a.get("problems") == [] if key == "problems_empty" else a.get(key) is True)
    check(f"C7 {sec}: {rep}" + (" + audit passed" if aud else ""), ok)

# C6 key sentences
for frag in ("12 of 27 flows, always by raising the source TTL from 254 to 255", "reached 11 flows", "reduced manipulated flows to 6 of 27",
             "an attacker who knew the screen reached 7", "F1 fell from 0.948--0.970 in development to 0.841--0.894", "0.5--2.0\\% of clean alerts",
             "does not show that LIME is more robust", "does \\emph{not} show that the deployed defense detected them",
             "rarity alone was not established", "Budget B (E0-B)", "Why the substitute-screen attacker failed (DEF-2-U)"):
    check(f"C6 '{frag[:50]}'", frag in body)

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
