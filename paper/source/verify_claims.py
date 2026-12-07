"""Read-only numerical-claim check of the paper against the stored results.

    python paper/source/verify_claims.py            (from the repository root)

The paper is paper/source/XAI_IDS_Research_Paper.tex (the source of paper/XAI_IDS_Research_Paper.pdf). Its results are given
in the text and in eight figures (PNG files in paper/source/figures/); it has no tables. Each check compares a statement in
the paper with the committed run outputs in results/ or, where no machine-readable output exists, with the per-experiment
report in docs/.

Checks:
  C1  E0 constrained attacks: for all eight variants the E0-B audit shows 0 D8 candidates and 0 confirmed LIME successes,
      with flows and candidates as stated (0/263 for the full-feature RF, XGBoost and MLP; the 26,597 candidate edits;
      Wilson 95% upper bounds 1.44%-1.47% recomputed from the eligible flows); totals of explanations against the reports;
  C2  DISC-1 against results/v3_runs_disc1/<run>/analysis.json (12/27 -> 0/27, McNemar p = 0.00049, T3 3/27 and T4 5/27
      on flows outside the original set);
  C3  attacker and defense flow counts (G4 12, G2 11, DEF-2 6, DEF-2-A 7, DEF-1 14) against the DEF-2-U baselines and the
      DEF-1 analysis; DEF-2-U outputs and audit (results-side checks retained from the previous manuscript's checker);
  C4  the eight figures: each PNG is present with the SHA-256 recorded here and is included in the paper, in order;
  C5  citations and references: every [n] resolves, every entry is cited, numbering in order of first citation, 24 entries,
      no self-authored references; supplement citations resolve in bibliography.tex, which repeats the
      paper's 24 references, and the supplement uses the paper's section numbering;
  C6  selected sentences carry the required numbers;
  C7  for each result the paper reports, the supporting report is present and the run's independent audit passed;
  C8  further numbers in the paper against results/ (official test, chronological split, RQ5, G4, TTL bins, DEF-2) and
      against the per-experiment reports in docs/.
Writes nothing; exits 1 if any check fails.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
C = R / "paper" / "source"
src = (C / "XAI_IDS_Research_Paper.tex").read_text(encoding="utf-8")
bib = (C / "bibliography.tex").read_text(encoding="utf-8")  # references of the supplementary material
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def wilson_upper(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    return ((p + z * z / (2 * n)) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def plain(t):
    """LaTeX source -> the text as printed (the paper uses only a few commands)."""
    t = re.sub(r"\\(?:textbf|emph|textsc)\{([^{}]*)\}", r"\1", t)
    for a, b in ((r"\%", "%"), (r"\_", "_"), (r"\&", "&"), (r"\#", "#"), (r"\$", "$")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


doc = src.split(r"\begin{document}", 1)[1]
body_src, refs_src = doc.split(r"\section*{References}", 1)
body = plain(body_src)
refs = plain(refs_src.split(r"\end{document}")[0])
report = lambda name: (R / "docs" / name).read_text(encoding="utf-8")
J = lambda p: json.loads((R / p).read_text(encoding="utf-8-sig"))

# C1 E0 (constrained attacks)
au = J("results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json")
check("C1 E0-B audit ok", au["audit_ok"] is True)
v = au["variants"]
for key, x in v.items():
    ok = x["d8"] == 0 and x["confirmed_lime_success"] == 0 \
        and (x["d11_successes"] == 0 or (x["d11_successes"] is None and key.startswith(("mlp", "logistic"))))
    check(f"C1 {key}: 0 D8, 0 confirmed LIME, 0 D11 ({x['flows_detected_audit']} flows)", ok)
check("C1 0/263 for full-feature RF, XGBoost and MLP",
      all(v[k]["flows_detected_audit"] == 263 for k in ("random_forest_full42", "xgboost_full42", "mlp_full42"))
      and "including 0/263 for each of the full-feature Random Forest, XGBoost, and MLP models" in body)
check("C1 263 flows in the pool (max over variants)", max(x["flows_detected_audit"] for x in v.values()) == 263
      and "a pool of 263 selected malicious flows" in body)
check("C1 26,597 candidate edits (largest variant)", max(x["candidates_detected_audit"] for x in v.values()) == 26597
      and "the 25% budget included 26,597 candidate edits" in body)
ws = [round(100 * wilson_upper(0, x["flows_detected_audit"]), 2) for x in v.values()]
check("C1 Wilson upper bounds 1.44%-1.47%", (min(ws), max(ws)) == (1.44, 1.47)
      and "approximately 1.44%–1.47%" in body, str((min(ws), max(ws))))
check("C1 271,146 explanations (10% budget) as in the E0 Budget-A report",
      "271,146" in report("e0_budgetA_report.md") and "evaluated 271,146 explanations for the 10% budget" in body)
check("C1 1,169,195 explanations as in the E0-B report",
      "1,169,195" in report("e0b_report.md") and "26,597 candidate edits and 1,169,195 explanations" in body
      and "more than 1.1 million explanations" in body)

# C2 DISC-1
d = J("results/v3_runs_disc1/disc1_20261124_210015/analysis.json")
dec = d["decisions"]
check("C2 T0 12 flows (132 confirmed candidates)", d["flows"]["T0"]["count"] == 12 and d["candidates"]["T0"]["confirmed"] == 132)
check("C2 T1 merged 254/255: 0 flows, 0 D8", d["flows"]["T1"]["count"] == 0 and d["candidates"]["T1"]["d8"] == 0
      and "fell from 12/27 to 0/27" in body)
check("C2 T1 p and verdict", abs(dec["H_cross_T1_vs_T0"]["mcnemar_exact_p"] - 0.00049) < 5e-6
      and dec["H_cross_T1_vs_T0"]["verdict"] == "supported" and "(exact McNemar p = 0.00049)" in body
      and "exact McNemar p-value of 0.00049" in body)
check("C2 T4 p and verdict (results)", abs(dec["H_rare_T4_vs_T0"]["mcnemar_exact_p"] - 0.143) < 5e-4
      and dec["H_rare_T4_vs_T0"]["verdict"] == "inconclusive")
check("C2 T3 continuous 3/27 and T4 equal-frequency 5/27", d["flows"]["T3"]["count"] == 3 and d["flows"]["T4"]["count"] == 5
      and "yielded 3/27 and 5/27, respectively" in body)
check("C2 T4 and T3 flows all new", dec["H_rare_T4_vs_T0"]["kept"] == 0 and dec["T3_vs_T0_descriptive"]["kept"] == 0
      and "on different flows from the original set" in body)

# C3 attacker and defense flow counts; DEF-2-U outputs
run = R / "results/v3_runs_def2u/d2u_20261125_154044"
an = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
st = json.loads((run / "evaluation_status.json").read_text(encoding="utf-8"))
ph = json.loads((run / "posthoc_diagnostic.json").read_text(encoding="utf-8"))
sub = json.loads((run / "substitute.json").read_text(encoding="utf-8"))
au2 = json.loads((run / "audit.json").read_text(encoding="utf-8"))
b = an["baselines"]
check("C3 G4 12 of 27", b["G4_at_100"] == 12 and "changed on 12 of 27 flows" in body and "confirmed displacement on 12 of 27 flows" in body)
check("C3 G2 multi-seed 11", b["G2"]["300"] == 11 and "A multi-seed attacker reached 11 flows" in body)
check("C3 DEF-2 screen 6 of 27", b["DEF2_nonadaptive"] == 6 and "cut manipulated flows to 6 of 27" in body
      and "reduced the observed count to 6 of 27 flows" in body)
check("C3 DEF-2-A screen-aware attacker 7", b["DEF2A"]["500"] == 7 and "an attacker who knew about the screen still succeeded on 7" in body)
d1 = J("results/v3_runs_def1/def1_20261123_211856/analysis/def1_analysis.json")
check("C3 DEF-1 14 of 27 against 12 undefended", d1["union_either"]["defended"]["flows"] == 14 and d1["union_either"]["undefended"]["flows"] == 12
      and "the observed count was 14 of 27 flows, compared with 12 of 27 without the defense" in body)
check("C3 DEF-1 cost: five LIME calls per explanation", d1["cost"]["lime_calls_per_displayed_explanation"] == 5
      and "Averaging five LIME runs" in body)
check("C3 DEF-2-U audit ok", au2["ok"] is True)
check("C3 DEF-2-U tau' = 1.0", sub["tau"] == 1.0)
check("C3 DEF-2-U fit maxima 0.304 / 0.125", f"{max(sub['transform_fit']['S1a']):.3f}" == "0.304" and f"{max(sub['transform_fit']['S1b']):.3f}" == "0.125")
check("C3 DEF-2-U 53,460 evaluations, 3.9% flagged", ph["evaluations"] == 53460 and f"{100 * ph['substitute_flag_rate']:.1f}" == "3.9")
check("C3 DEF-2-U 2,033 unique candidates", st["unique_candidates"] == 2033)
check("C3 DEF-2-U 0 D8 / 0 confirmed / 0 success", st["d8_candidates"] == 0 and st["confirmed_candidates"] == 0 and st["transfer_success_candidates"] == 0)
check("C3 DEF-2-U primary 0/27, Wilson and CP", an["primary"]["transfer_success_flows"] == 0 and an["primary"]["wilson95"] == [0.0, 0.1246]
      and an["primary"]["clopper_pearson95"] == [0.0, 0.1277])
check("C3 DEF-2-U deployed flagged 8", st["deployed_flagged"] == 8)
check("C3 DEF-2-U McNemar vs DEF-2-A 0.016", abs(an["comparisons"]["vs_DEF2A_at_500_equal_candidates_and_LIME"]["mcnemar_exact_p"] - 0.015625) < 1e-12)
check("C3 DEF-2-U 238 of 304 (post hoc)", ph["g4_d8"]["evaluated_in_def2u_search"] == 238 and ph["g4_d8"]["substitute_flagged_when_evaluated"] == 238)
check("C3 DEF-2-U T' range 1.02-1.13", f"{ph['g4_d8']['substitute_T_quartiles'][0]:.2f}" == "1.02" and f"{ph['g4_d8']['substitute_T_quartiles'][4]:.2f}" == "1.13")
check("C3 DEF-2-U calibration 2,392 LIME", sub["lime_calls"] == 2392)

# C4 the eight figures
FIGS = {  # SHA-256 of the PNG files, identical in pixels to the images in paper/XAI_IDS_Research_Paper.pdf
    "fig1.png": "a77ce8fab5f359c247eb57194815a3894364f9ff5c3a48bec6aa6e5f2e859ead",
    "fig2.png": "ce3a142f4ad4c3a51d84c64c30667cd888950b3c1551534cb775de43a2c3670a",
    "fig3.png": "9ef6a28983526ff23955e75cc35b54f76bd842b99ac1b2cc64d5259d3d9ea46a",
    "fig4.png": "06760f84144a0dbb20b4bac1a3d0e55d15162508806d419aaa2875a57a2a20bc",
    "fig5.png": "d99abf9c4a4d2ccecb5edcc97b3473d793cf56e01fbd201a0242a542d670513e",
    "fig6.png": "6561acdc902646f19fedf2dae827d706e36778ff4ad0a7a5409f2ee629146e07",
    "fig7.png": "67e41b8eb5ea2cc26831f50360450561076afd353837c540cdd3a79a8df7a5f7",
    "fig8.png": "c18f35cbcf2379151c8a7909a9c3669be3da6803f16a732968bd2efbfdb6c124",
}
for name, h in FIGS.items():
    p = C / "figures" / name
    check(f"C4 figures/{name} unchanged", p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == h)
check("C4 figures included in order with eight captions",
      re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", body_src) == list(FIGS) and body_src.count(r"\caption{") == 8)

# C5 citations, references and abstract
entries = dict(re.findall(r"\[(\d+)\] (.*?)(?= \[\d+\] |$)", refs))
nums = sorted(int(k) for k in entries)
check("C5 24 numbered reference entries", nums == list(range(1, 25)), str(nums))
cited = [int(n) for n in re.findall(r"\[(\d+)\]", body)]
first = []
for n in cited:
    if n not in first:
        first.append(n)
check("C5 every citation resolves", set(cited) <= set(nums), str(sorted(set(cited) - set(nums))))
check("C5 every reference entry is cited", set(nums) <= set(cited), str(sorted(set(nums) - set(cited))))
check("C5 references numbered in order of first citation", first == sorted(first) == nums)
check("C5 no author-year citations left", not re.search(r"\[[A-Z][^\]]*(?:19|20)\d\d\]|[a-z] \[(?:19|20)\d\d\]", body))
check("C5 no self-authored references (Sotov/Ghiday)", not re.search(r"Sotov|Ghiday", refs))
keys = re.findall(r"\\bibitem\{([^}]+)\}", bib)
supp = "".join((C / f).read_text(encoding="utf-8") for f in ("supplement_body.tex", "supplement_s6.tex", "supplement_s7.tex", "supplement_s8.tex"))
cited_supp = {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", supp) for k in grp.split(",")}
check("C5 every supplement citation exists in bibliography.tex", cited_supp <= set(keys), str(sorted(cited_supp - set(keys))))
def detex(t):
    for x, y in (("``", "“"), ("''", "”"), ("`", "‘"), ("'", "’"), ("--", "–"), (r"\c{C}", "Ç"), (r"\&", "&"), (r"\%", "%"), (r"\_", "_")):
        t = t.replace(x, y)
    return re.sub(r"\s+", " ", t).strip()
supp_refs = [detex(e) for e in re.findall(r"\\bibitem\{[^}]+\} (.*?)(?=\n\\bibitem|\n\\end\{thebibliography\})", bib, re.S)]
paper_refs = [re.sub(r"\s+", " ", entries[str(n)]).strip() for n in nums]
check("C5 supplement repeats the paper's 24 references in the same order", supp_refs == paper_refs,
      str([i + 1 for i, (x, y) in enumerate(zip(supp_refs, paper_refs)) if x != y][:5]) + f" {len(supp_refs)} entries")
supp_all = supp + (C / "supplement_header.tex").read_text(encoding="utf-8")
check("C5 supplement has no references to the earlier manuscript (v5 section or table numbers)",
      not re.search(r"revision v5|class-submission|main Table|Sections?~\d|Section \d|Table~\d", supp_all))
check("C5 no self-authored references in bibliography.tex", not re.search(r"Sotov|Ghiday", bib))
check("C5 no empty citations", r"\cite{}" not in supp and "[]" not in body)
check("C5 sections VI-VIII present after the Discussion",
      re.findall(r"\\section\{([^}]+)\}", body_src)[-4:] == ["DISCUSSION", "Threats to Validity", "Ethical Considerations", "Conclusion"])

# C6 key sentences
for frag in ("changed on 12 of 27 flows, every time by raising the source TTL from 254 to 255", "A multi-seed attacker reached 11 flows",
             "cut manipulated flows to 6 of 27", "an attacker who knew about the screen still succeeded on 7",
             "F1 fell from 0.948–0.970 to 0.841–0.894", "with 0.5– 2.0% false alarms on clean alerts",
             "it would be misleading to conclude that LIME is more secure", "All of our results are feature-space results",
             "we found no confirmed explanation-spoofing success for the 263 tested attack flows",
             "Every one of the 304 Random Forest candidates meeting the held-out LIME condition changed source TTL (sttl) from 254 to 255"):
    check(f"C6 '{frag[:50]}'", frag in body)

# C7 support for each result the paper reports: report present, run audit passed
SUPPORT = [  # (result, report, audit file or None, how the audit records success)
    ("IV.A official test (P1)", "docs/p1_official_test_report.md", "results/v3_official_test/official_20261120_110058/audit.json", "metrics_hash_ok"),
    ("IV.A capture periods", "docs/p1_day_composition_report.md", None, None),
    ("IV.A chronological split (P2)", "docs/p2_chrono_report.md", "results/v3_validation/p2_chrono/p2_20261120_113113/audit.json", "metrics_hash_ok"),
    ("IV.B E0 Budget A", "docs/e0_budgetA_report.md", "results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json", "audit_ok"),
    ("IV.B E0 Budget B", "docs/e0b_report.md", "results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/audit.json", "audit_ok"),
    ("IV.B SS-1", "docs/ss1_tier0_report.md", None, None),
    ("IV.C RQ5", "docs/rq5_report.md", "results/v3_runs_rq5/rq5_20261123_145352/audit.json", "ok"),
    ("IV.B G1", "docs/g1_primary_report.md", "results/v3_runs_g1/g1_primary_audit.json", "problems_empty"),
    ("IV.D G4", "docs/g4_primary_report.md", "results/v3_runs_g4/g4_primary_20261119_045238_audit.json", "ok"),
    ("IV.E worked example", "docs/g4_harm_example.md", None, None),
    ("IV.D G4 no_ttl39", "docs/g4_secondary_report.md", "results/v3_runs_g4/g4_secondary_20261119_182220_audit.json", "ok"),
    ("IV.E DISC-1", "docs/disc1_report.md", "results/v3_runs_disc1/disc1_20261124_210015/audit.json", "audit_ok"),
    ("IV.D G2", "docs/g2_report.md", "results/v3_runs_g2/g2_20261123_160123/audit.json", "ok"),
    ("III DEF-2 parts", "docs/def2_feasibility_report.md", None, None),
    ("IV.F DEF-2", "docs/def2_results_report.md", "results/v3_runs_def2/def2_20261120_065635/evaluation_audit.json", "thresholds_unchanged_after_evaluation"),
    ("IV.F DEF-1", "docs/def1_report.md", "results/v3_runs_def1/def1_20261123_211856/audit.json", "ok"),
    ("IV.F DEF-2-A", "docs/def2_adaptive_report.md", "results/v3_runs_def2_adaptive/d2a_20261124_000207/audit.json", "ok"),
    ("III DEF-2-U", "docs/def2u_report.md", "results/v3_runs_def2u/d2u_20261125_154044/audit.json", "ok"),
    ("supplement P3", "docs/p3_argus_report.md", "results/v3_validation/p3_argus/p3_20261120_101821/run/audit.json", "measured_hash_ok"),
    ("supplement transfer check", "docs/g4_transfer_flow74771.md", None, None),
    ("supplement category table", "docs/category_results_report.md", None, None),
]
for sec, rep, aud, key in SUPPORT:
    ok = (R / rep).is_file()
    if aud:
        a = J(aud)
        ok = ok and (a.get("problems") == [] if key == "problems_empty" else a.get(key) is True)
    check(f"C7 {sec}: {rep}" + (" + audit passed" if aud else ""), ok)

# C8 further numbers in the paper
m = J("results/v3_official_test/official_20261120_110058/metrics.json")["models"]
f1 = [x["f1"] for x in m.values()]
check("C8 official-test F1 0.841-0.894 (all eight)", (f"{min(f1):.3f}", f"{max(f1):.3f}") == ("0.841", "0.894")
      and "F1 decreased to between 0.841 and 0.894 for every configuration" in body)
check("C8 RF full42 0.894, XGBoost full42 0.891 on the official test",
      f"{m['random_forest|full42']['f1']:.3f}" == "0.894" and f"{m['xgboost|full42']['f1']:.3f}" == "0.891"
      and "from 0.969 to 0.894" in body and "from 0.970 to 0.891" in body)
rec = [x["recall"] for x in m.values()]
check("C8 official-test attack recall 95.8%-98.8%", (f"{100 * min(rec):.1f}", f"{100 * max(rec):.1f}") == ("95.8", "98.8")
      and "remained high at 95.8%–98.8%" in body)
fpr = [x["fpr"] for x in m.values()]
check("C8 official-test FPR 26.5%-39.1%", (f"{100 * min(fpr):.1f}", f"{100 * max(fpr):.1f}") == ("26.5", "39.1")
      and "to 26.5%–39.1% on the official test set" in body)
auc = [x["roc_auc"] for k, x in m.items() if not k.startswith("logistic")]
check("C8 official-test ROC-AUC 0.970-0.981 (principal families)", (f"{min(auc):.3f}", f"{max(auc):.3f}") == ("0.970", "0.981")
      and "remained between 0.970 and 0.981" in body)
ttl = J("results/v3_official_test/official_20261120_110058/metrics.json")["ttl_comparison_full42_minus_no_ttl39"]
check("C8 removing TTL features changes official-test F1 by < 0.01", max(abs(x["f1"]["point"]) for x in ttl.values()) < 0.01
      and "changed official-test F1 by less than 0.01" in body)
p1 = report("p1_official_test_report.md")
check("C8 development F1 and FPR as in the P1 report", all(s in p1 for s in ("0.969", "0.970", "7.9", "18.1"))
      and "between 0.948 and 0.970" in body and "from 7.9%–18.1% during development" in body)
p2 = J("results/v3_validation/p2_chrono/p2_20261120_113113/metrics.json")["t_minus_r"]
dp = max(abs(x["f1"]["point"]) for k, x in p2.items() if not k.startswith("logistic"))
check("C8 chronological split |dF1| <= 0.0006 (principal families)", f"{dp:.4f}" == "0.0006" and "(absolute change at most 0.0006)" in body, str(dp))
rq = J("results/v3_runs_rq5/rq5_20261123_145352/rq5_results.json")["variants"]
lm = {k: x["primary"]["top10_jaccard"]["lime_median"] for k, x in rq.items()}
sm = {k: x["primary"]["top10_jaccard"]["shap_median"] for k, x in rq.items()}
check("C8 RQ5 LIME median Jaccard 1.000 in all four variants", len(lm) == 4 and all(x == 1.0 for x in lm.values())
      and "median top-ten Jaccard similarity of 1.000 in all four variants" in body)
check("C8 RQ5 TreeSHAP medians 0.858-0.952, lowest for XGBoost full42",
      (f"{min(sm.values()):.3f}", f"{max(sm.values()):.3f}") == ("0.858", "0.952") and min(sm, key=sm.get) == "xgboost_full42"
      and "TreeSHAP medians ranged from 0.858 to 0.952" in body, str(sm))
g4 = J("results/v3_runs_g4/analysis_g4v3_primary_20261119_045238/analysis.json")["features_and_physical"]["random_forest_full42"]["d8"]
check("C8 G4 304 D8 candidates, all changing sttl", g4["n"] == 304 and g4["feature_counts"]["sttl"] == 304)
g4r = report("g4_primary_report.md")
check("C8 G4 132 confirmed: 128 violate a checked rule, 4 unresolved (G4 report)", "128" in g4r and "132" in g4r
      and "Of 132 independently confirmed successful candidate edits, 128 violated a checked networkflow rule and four had unresolved dependencies".replace("networkflow", "network-flow") in body)
td = J("results/v3_runs_g4/analysis_g4v3_primary_20261119_045238/ttl_diagnostic.json")
check("C8 sttl bins <=62, 62-254, >254; 11 of 139,520 training rows in the top bin",
      td["training_sttl"]["n"] == 139520 and td["training_sttl"]["top_values"]["255"] == 11
      and td["lime_sttl_bins"]["random_forest_full42"]["sttl_bin_names"] == ["sttl <= 62.00", "62.00 < sttl <= 254.00", "sttl > 254.00"]
      and "only 11 of 139,520 development-training rows occupied the highest bin" in body)
ev = J("results/v3_runs_def2/def2_20261120_065635/evaluation.json")
rf = ev["results"]["random_forest"]["g4_rf_d14_confirmed"]
check("C8 DEF-2 flagged 100 of 132 confirmed candidates, 6 flows remain", rf["flagged"] == 100 and rf["flows_with_an_unflagged_confirmed_candidate"] == 6
      and rf["flows_with_confirmed"] == 12 and "flagged 100 of 132 confirmed successful candidate edits" in body)
rates = [ev["results"][k][g]["rate"] for k in ("random_forest", "xgboost", "mlp") for g in ("V_A", "V_N")]
check("C8 DEF-2 false-flag rates 0.5%-2.0% (groups of 200)", (min(rates), max(rates)) == (0.005, 0.02)
      and "the false-flag rates ranged from 0.5% to 2.0%" in body)
sec = [ev["timing"][k]["seconds_per_screening"] for k in ("random_forest", "xgboost", "mlp")]
check("C8 DEF-2 runtime 0.28-1.39 s per alert", (f"{min(sec):.2f}", f"{max(sec):.2f}") == ("0.28", "1.39")
      and "Runtime was 0.28–1.39 seconds per alert" in body)
hx = report("g4_harm_example.md")
check("C8 worked example (flow 55149) numbers as in its report", all(s in hx for s in ("55149", "0.0245", "0.750", "0.818", "0.804", "0.869"))
      and all(s in body for s in ("Worms flow 55149", "0.0245 seconds to zero", "0.750 against a flow-specific seed-noise minimum of 0.818",
                                  "0.804 against a corresponding minimum of 0.869")))
check("C8 505 passing tests as in the DEF-2-U report", "505" in report("def2u_report.md") and "recorded 505 passing tests" in body)
check("C8 duplicate-disjoint split 139,520 / 34,881", "139,520" in report("g4_primary_report.md") and "34,881" in report("v3_attack_sample_report.md")
      and "139,520 training and 34,881 validation records" in body)

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
