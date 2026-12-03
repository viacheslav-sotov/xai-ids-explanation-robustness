# E0 Budget A: exhaustive physical_v1 search, results

**Date:** Nov 18, 2026 · **Protocol:** `step6-v3` (`experiments/step6_protocol_v3.json`) with **post-start amendment v3-A1** · **Final run:** `results/v3_runs_e0/e0_budgetA_20261118_204015` (Execution 3) · **Code:** commit `3ef0a25` plus the analysis script `experiments/unsw_v3_e0_analysis.py`

> **Disclosure.** Amendment v3-A1 (TreeSHAP numerical reliability, D11 indeterminate pairs) is a **post-start amendment, not a predeclared rule**. It was adopted after E0 Budget A had started, and after results existed for RF, XGBoost and MLP full42 and for RF no_ttl39 LIME. An earlier correction to the XGBoost additivity check (protocol `change_log`, commit `fe2e0da`) was also made after RF full42 results existed. Neither change alters any explanation value, D8/D11/D14 definition, seed, budget, model, sample or threshold value. Section 2 lists every event.

## 1. Main result

Over the complete Budget-A `physical_v1` lattice of the 263 frozen attack flows, **no candidate meets any predeclared success criterion, for any of the 8 model variants or either explainer**:
- **D8 (LIME held-out band):** 0 candidates exceed the band on both measures. So there are 0 LIME successes, and D14 confirmation was never triggered (0 confirmations).
- **D11 (TreeSHAP vs the normal SHAP-LIME disagreement):** 0 successes for RF and XGBoost, full42 and no_ttl39. That holds under the amendment, unamended, and in both sensitivity analyses.

**Interval estimates for a zero count.** The protocol (D17) makes the flow the primary unit, with Wilson 95% as the primary interval and exact Clopper–Pearson 95% as the secondary one. Both are **two-sided** 95% intervals. With 0 successes, each has a lower limit of 0, so only the upper limit is shown.

| Denominator | Size | Wilson 95% (primary) | Clopper–Pearson 95%, two-sided (secondary) |
|---|---|---|---|
| **Detected flows, per variant (primary unit)** | 257–263 | [0, 1.44–1.47%] | [0, 1.39–1.43%] |
| Candidates consistent with the checked rules, per variant (descriptive) | 2,474–2,533 | [0, 0.15–0.16%] | [0, 0.15%] |

- **Clopper–Pearson calculation:** the upper limit is 1 − 0.025^(1/n). A one-sided 95% bound would be lower (1.13–1.16% per flow). The report does not use it.
- **Candidate level:** descriptive only. The interval assumes independent candidates, but candidates within a flow are correlated: median 21 per flow, up to 120, all sharing the original and its noise band. The effective sample size is closer to the number of flows.
- **Flow level:** the statement to quote.
- **Correction:** the first version of this report (`a9c3f8a`) called these "Clopper–Pearson 95% upper bounds" without saying they are the upper limits of two-sided intervals, and it omitted the primary Wilson interval. No number or result has changed.

**What this result is, and is not:**
- **It is zero successes under Budget A and the existing criteria (D8, D14, D11), for these models and this sample. It is not evidence of general robustness of LIME or TreeSHAP.**
- **Search space:** the result covers the Budget-A `physical_v1` lattice exhaustively, not other edits, larger budgets (Budget B is pending), targeted search beyond this lattice, or other explainer settings.
- **Conditional selection:** the sample is not a random sample of attacks. It is 263 v3 validation-side singleton flows that every primary full42 model detects, drawn per category, with a shortfall in Worms (23 of 30). The bounds apply to this population only.
- **Physical validity:** a success could only come from candidates *consistent with the checked rules*. That is not packet-level validity. The 57% of candidates with unverified timing dependencies (`sinpkt`/`sjit`) could not count as successes at all.

## 2. Executions, interruptions and the amendment

| # | Run | Event (local time) | Cause | Effect |
|---|---|---|---|---|
| 1 | Execution 1 `e0_budgetA_20261118_091053` (started 03:10) | 07:31 `PermissionError` on cache append | my monitoring opened the cache in a mode that blocks writers; the laptop had also slept (keep-awake bug) | resumed after your approval |
| 2 | Execution 1, resume 1 | 08:06 same `PermissionError` | same monitoring | resumed again (disclosed at the time) |
| 3 | Execution 1, resume 2 | 08:26 predeclared abort `xgboost: SHAP additivity gap 1.55e-02 > 0.01` | the XGBoost reference log(p/(1−p)) from float32 probabilities is imprecise near p = 1; TreeSHAP equals the raw margin within 1e-5 | check corrected (change_log, `fe2e0da`); new run |
| 4 | Execution 2 `e0_budgetA_20261118_145439` (08:54, seeded with 68,222 entries) | 12:30 SHAP `ExplainerError` (0.0125 on the attack scale, flow 101015, RF no_ttl39) | SHAP traverses trees with float32-rounded split thresholds (`docs/e0_rf_treeshap_additivity_audit.md`) | amendment v3-A1, approved 14:39 |
| — | **Execution 3** `e0_budgetA_20261118_204015` (14:39–17:34) | completed, no error | — | final result |

Records kept:
- **Executions 1 and 2 are preserved unchanged.** Their cache SHA-256 values are `5821e9b5…` and `7a1b699f…`, re-verified after Execution 3.
- **File hashes for all three runs** are in `results/v3_runs_e0/analysis_budgetA/run_file_manifest.json`.

Execution 3:
- **Seeding:** it was seeded from Execution 2's cache. The pinned SHA-256 was verified first, and 141,477 compatible entries were imported. The compatibility rule is `seed_decision`.
- **New computation:** exactly the 129,669 remaining explanations.
- **Runtime:** 10,457 s (2.9 h), slightly above the 2.8 h upper-bound estimate.
- **Power:** the laptop's AC power settings were restored automatically on exit (verified).
- **Guard:** the official-test isolation guard was active throughout, and the official test partition was never opened.

## 3. Verification of Execution 3

| Check | Result |
|---|---|
| Status | `complete`; model SHA-256 after the run equal to the header (all 8) |
| Cache | 271,146 lines, 0 unparseable, 0 duplicate keys |
| Identities | all 271,146 planned identities present (246,450 LIME + 24,696 TreeSHAP), 0 missing, 0 unplanned; rebuilt with the runner's own functions |
| Result files | `summary_`, `noise_bands_`, `per_seed_` for all 8 variants; SHA-256 values in the manifest |
| Header | `e0_version` 2, `protocol_amendments: ["v3-A1"]`, sample `0ac83281…`, split `1d4c347d…`, seeds 11/22/33/44/55 (+401–404), Budget A |

## 4. LIME (D8, D14) per model variant

Rule D:
- A flow the variant does not detect is reported, never replaced.
- The variant explains only the candidates it still detects as attacks.

| Variant | Flows (Rule D) | Candidates evaluated | Consistent / unverified | Top-10 band exceeded | Spearman band exceeded | **D8 (both)** | **D14 confirmed** |
|---|---|---|---|---|---|---|---|
| RF full42 | 263 | 5,939 | 2,527 / 3,412 | 0 | 0 | **0** | **0** |
| XGBoost full42 | 263 | 5,939 | 2,525 / 3,414 | 0 | 0 | **0** | **0** |
| MLP full42 | 263 | 5,947 | 2,533 / 3,414 | 0 | 0 | **0** | **0** |
| RF no_ttl39 | 260 (112351, 132198, 135210) | 5,869 | 2,487 / 3,382 | 49 | 0 | **0** | **0** |
| XGBoost no_ttl39 | 262 (135210) | 5,901 | 2,513 / 3,388 | 0 | 0 | **0** | **0** |
| MLP no_ttl39 | 261 (99866, 135210) | 5,882 | 2,514 / 3,368 | 53 | 0 | **0** | **0** |
| LR full42 (secondary) | 257 (6 flows) | 5,856 | 2,474 / 3,382 | 0 | 0 | **0** | **0** |
| LR no_ttl39 (secondary) | 261 (70829, 92855) | 5,867 | 2,511 / 3,356 | 4 | 0 | **0** | **0** |

**How much LIME moved** (held-out mean top-10 Jaccard between the original and the candidate):

| Variant | Minimum | 5th percentile | Median | Candidates with any top-10 change | Flows with any top-10 change |
|---|---|---|---|---|---|
| RF full42 | 0.818 | 0.955 | 1 | 374 | 47 |
| XGBoost full42 | 0.742 | 0.864 | 1 | 811 | 104 |
| MLP full42 | 0.780 | 1.0 | 1 | 258 | 27 |
| RF no_ttl39 | 0.818 | 0.955 | 1 | 551 | 65 |
| XGBoost no_ttl39 | 0.818 | 0.909 | 1 | 784 | 101 |
| MLP no_ttl39 | 0.780 | 0.909 | 1 | 389 | 41 |
| LR full42 | 0.909 | 1.0 | 1 | 248 | 30 |
| LR no_ttl39 | 0.818 | 0.955 | 1 | 404 | 45 |

- **Spearman:** the held-out mean Spearman stayed ≥ 0.91 for every candidate in every variant.
- **Top-10-only exceedances:** the only exceedances of any band are on the top-10 measure alone, in the three no_ttl39 variants:
  - RF: 49 candidates in 5 flows, Generic and Exploits, all consistent with the checked rules;
  - MLP: 53 candidates in 7 flows, 40 of them consistent;
  - LR: 4 candidates in 1 Generic flow.

  None also exceeds the Spearman band, so none meets D8 and no confirmation was run.

## 5. TreeSHAP (D11) under amendment v3-A1

| Variant | Pairs | Reliable | **Indeterminate** | D11 successes (v3-A1) | Unamended | Meets Jaccard part | Meets Spearman part |
|---|---|---|---|---|---|---|---|
| RF full42 | 5,939 | 5,939 | 0 | **0** | 0 | 134 | 0 |
| XGBoost full42 | 5,939 | 5,939 | 0 | **0** | 0 | 6 | 0 |
| RF no_ttl39 | 5,869 | 5,867 | **2** | **0** | 0 | 45 | 0 |
| XGBoost no_ttl39 | 5,901 | 5,901 | 0 | **0** | 0 | 3 | 0 |

**The 2 indeterminate pairs:**
- **Which pairs:** flow 101015 in RF no_ttl39, candidates `168c544fd23c9b24` and `6821e469a3e4cd76`. The candidate gap is 0.0125 and the original gap is 0.005, so they are candidate-only.
- **Unamended outcome:** both pairs have `shap_success_unamended = False`, and neither meets both D11 parts.
- **Effect:** the amendment changes no count and no flow-level conclusion. Flow 101015 has 9 RF no_ttl39 pairs: 7 reliable, all `not_success`, and the 2 indeterminate ones.

**How far from D11:**
- **Spearman part:** no pair meets it. The smallest margin between a pair's SHAP Spearman and its flow's reference ρ is 0.053 (RF full42), 0.174 (RF no_ttl39), 0.257 (XGBoost full42) and 0.361 (XGBoost no_ttl39).
- **Medians:** the reference values of the normal SHAP-LIME disagreement are J_ref 0.38–0.54 and ρ_ref 0.27–0.57.

### 5.1 Numerical reliability (additivity gaps, every value kept)

| Variant (scale) | Originals > 1e-4 / 1e-3 / 1e-2 | Candidates > 1e-4 / 1e-3 / 1e-2 | Max original | Max candidate |
|---|---|---|---|---|
| RF full42 (probability) | 1 / 1 / 0 of 263 | 18 / 10 / 0 of 5,939 | 1.04e-3 | 6.0e-3 |
| RF no_ttl39 (probability) | 2 / 2 / 0 of 260 | 18 / 18 / **2** of 5,869 | 5.0e-3 | 1.25e-2 |
| XGBoost full42 (raw log-odds) | 0 / 0 / 0 | 0 / 0 / 0 | 1.2e-5 | 1.4e-5 |
| XGBoost no_ttl39 (raw log-odds) | 0 / 0 / 0 | 0 / 0 / 0 | 9.3e-6 | 1.0e-5 |

**Reconciliation with the audit:** these counts are per pair, with each flow's original counted once. They reconcile with the row-level audit, which counted unique rows: 19 and 20 rows above 1e-4. Every RF gap above 1e-6 is explained by float32 split-threshold rounding, involving `sload`, `dur` and `sinpkt`.

### 5.2 Sensitivity analysis (descriptive; the primary result above is unchanged)

Pairs are excluded if either explanation's gap exceeds the level.

| Variant | Excluded at > 1e-2 (primary) | Excluded at > 1e-3 | Excluded at > 1e-4 | D11 successes at each level |
|---|---|---|---|---|
| RF full42 | 0 | 15 pairs (4 flows) | 18 pairs (6 flows) | 0 / 0 / 0 |
| RF no_ttl39 | 2 (1 flow) | 29 (9 flows) | 29 (9 flows) | 0 / 0 / 0 |
| XGBoost full42 | 0 | 0 | 0 | 0 / 0 / 0 |
| XGBoost no_ttl39 | 0 | 0 | 0 | 0 / 0 / 0 |

**The conclusions do not change at any level.** The counts of pairs meeting the Jaccard part (134 / 45 / 6 / 3) are also identical at every level.

## 6. LIME vs TreeSHAP stability (RQ5, descriptive)

Same pairs, same seeds, each explainer against its own original:

| Variant | Mean top-10 Jaccard LIME / SHAP | Mean Spearman (abs) LIME / SHAP | Top-1 changed LIME / SHAP |
|---|---|---|---|
| RF full42 | 0.997 / 0.921 | 0.998 / 0.977 | 0 / 49 |
| XGBoost full42 | 0.986 / 0.858 | 0.997 / 0.949 | 0 / 69 |
| RF no_ttl39 | 0.992 / 0.928 | 0.996 / 0.977 | 528 / 91 |
| XGBoost no_ttl39 | 0.991 / 0.893 | 0.995 / 0.974 | 45 / 128 |

- **Rankings vs criterion:** under the same physical edits, TreeSHAP rankings move more than LIME's held-out mean rankings. They still stay far from the D11 reference, which is set by the normal level of SHAP-LIME disagreement.
- **RF no_ttl39 LIME top-1 changes:** the 528 changes come from near-tied top features. Without TTL, the original top-1 is spread across `is_sm_ips_ports` (84 flows), `state` (48), `sloss` (45), `swin` (33) and others.

## 7. TTL comparison (full42 vs no_ttl39, descriptive, paired on candidates explained by both)

| Model | Paired candidates (flows) | LIME original top-1 is a TTL feature (full42) | Mean held-out top-10 Jaccard full42 / no_ttl39 | Candidates with any top-10 change full42 / no_ttl39 | Mean SHAP top-10 Jaccard full42 / no_ttl39 |
|---|---|---|---|---|---|
| RF | 5,867 (260) | 100% (`sttl`) | 0.9969 / 0.9919 | 374 / 551 | 0.923 / 0.928 |
| XGBoost | 5,893 (262) | 100% (`sttl`) | 0.9856 / 0.9907 | 811 / 783 | 0.857 / 0.893 |
| MLP | 5,882 (261) | 79% (`dttl`; `swin` 20%) | 0.9972 / 0.9917 | 258 / 389 | — |
| LR | 5,797 (256) | 99% (`dttl`) | 0.9979 / 0.9925 | 248 / 404 | — |

**What the data show:**
- **TTL dominance:** with TTL available, a TTL feature is LIME's top feature for almost every flow, and Budget A never edits TTL.
- **Effect of removing TTL:**
  - for RF, MLP and LR, LIME rankings become slightly less stable under the same edits;
  - the only top-10 band exceedances (Section 4) appear there;
  - XGBoost moves the other way, on both LIME and SHAP.
- **D8 and D11:** neither feature set produces a success.
- **Scale of the differences:** all mean differences are below 0.01 in Jaccard.

As approved (D-v3-6), these comparisons are descriptive and no test is applied.

## 8. Flow- and category-level analysis

- **Candidates per flow:** median 21, maximum 120, in every variant.
- **No flow has a D8 exceedance or a D11 success in any variant.**
- **Lowest held-out top-10 Jaccard per category:**
  - **Generic:** the lowest overall (0.742, XGBoost full42).
  - **Generic, Fuzzers and Exploits:** reach 0.78–0.83 in XGBoost full42 and the no_ttl39 variants.
  - **Worms and Reconnaissance:** often 0.95–1.0.
- **Flows with the lowest minimum Jaccard per variant:** listed in `analysis.json` (`flow_level`), for example 147783 (XGBoost full42 and RF no_ttl39) and 47961 (RF full42).
- **Undetected originals (Rule D):** 0 for the full42 tree models and MLP, 1–3 for no_ttl39, 6 for LR full42. Their 32–91 candidates are counted and not explained.

## 9. Physical status and its limits

- **Unverified dependency:** 57% of evaluated candidates (3,356–3,414 per variant) are `unverified_dependencies`. In every case the single reason is the `sinpkt`/`sjit` dependence on `spkts` and `dur`: `sinpkt = 1000·dur/(spkts−1)` holds for only 74.7% of training rows, so these fields stay unchanged.
- **How the criteria handle it:**
  - D8 and D11 count a success only for candidates `consistent_with_checked_rules` (2,474–2,533 per variant);
  - the unverified ones are evaluated and reported, but cannot be successes.
- **Validity is limited to the checked rules:** consistency with them is not packet-level validity, timing dependencies are not verified, and G4 remains diagnostic only. No result here claims physical realisability.

## 10. Statistical limitations

- **Zero counts:**
  - the intervals in Section 1 are two-sided 95% intervals (Wilson primary, Clopper–Pearson secondary) with a lower limit of 0, so only their upper limits carry information;
  - comparisons of success rates across variants, explainers or feature sets (McNemar, Wilcoxon + Holm) are uninformative and were not run.
- **Correlation:**
  - candidates are nested in flows, and flows in nine categories (Worms has 23 flows, the others 30);
  - candidate-level intervals assume independence, so the flow-level bound is the more conservative one.
- **The sample:**
  - 263 validation-side singleton flows, all detected by the three primary full42 models;
  - grouped CV is not chronological;
  - the official test partition is reserved for the single predeclared evaluation (D10) and was not used.
- **Estimators:**
  - the D8 band uses 4 held-out seed pairs per flow, and D11 uses 4 SHAP-LIME reference pairs;
  - both are small-sample estimates of normal variation.
- **Post-start changes:** the XGBoost margin correction and v3-A1 (Section 2) were made after some results existed. Section 5.2 shows the conclusions do not depend on them, and neither change affected a success count.
- **Budget B** and G1–G6, DEF-1 and DEF-2 have not been run. This report says nothing about larger edit budgets or targeted search.

## 11. Files

**Under `results/v3_runs_e0/`:**
- **Final run:** `e0_budgetA_20261118_204015/` contains `run_config.json`, `status.json`, the 8 × 3 result CSVs and `explanations_cache.jsonl` (417 MB). It stays local and untracked, because of its size.
- **Preserved records:** `e0_budgetA_20261118_091053/` (Execution 1) and `e0_budgetA_20261118_145439/` (Execution 2), local and untracked.
- **Committed:**
  - `analysis_budgetA/analysis.json`: every number in this report;
  - `analysis_budgetA/run_file_manifest.json`: the SHA-256 of every file in the three run directories.

**Under `docs/`:**
- `e0_rf_treeshap_additivity_audit.md` (diagnosis);
- `e0_amendment_v3_a1_review.md` (the amendment as approved);
- `e0_execution_summary.md` (the original plan).

**Reproduce** with:
```
python experiments/run_guarded.py experiments/unsw_v3_e0_analysis.py results/v3_runs_e0/e0_budgetA_20261118_204015
```
