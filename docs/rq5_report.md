# RQ5 / H4: matched LIME–TreeSHAP comparison, results

**Status:** descriptive and predeclared (protocol v3, decision D-v3-7). The implementation details were frozen beforehand in `docs/rq5_analysis_spec.md` (commit 9d76b23, Nov 23, 2026).

**Run:**
- `results/v3_runs_rq5/rq5_20261123_145352/`: `rq5_results.json`, `flow_level_*.csv`, `manifest.json`, `audit.json`.
- Runner `experiments/unsw_rq5_analysis.py`; independent audit `experiments/unsw_rq5_audit.py`.

**What was and was not done:**
- No new explanation was computed. The analysis aggregates the per-candidate metrics that E0 Budget A stored, run `e0_budgetA_20261118_204015`, with all inputs checked against the E0 file manifest.
- The official test partition was not read; both scripts ran under the guard.

## 1. Design

- **Question (RQ5):** under the same edits, does TreeSHAP's ranking change differently from LIME's?
  - **H4:** the two explainers show different distributions of ranking change under matched candidates.
- **Candidates:** every E0 Budget A `physical_v1` candidate, on the frozen 263-flow sample.
  - Only candidates that the variant still detects; flows the variant does not detect are excluded (Rule D).
- **Variants:** the four with TreeSHAP: Random Forest and XGBoost, each with all 42 features and without TTL (39).
- **Pairing:** each explainer is compared with its own explanation of the unmodified flow, on identical candidates.
  - **LIME:** mean over held-out seeds 22, 33, 44 and 55, with the original and the candidate explained on the same seed.
  - **TreeSHAP:** deterministic, with the pinned 100-row background.
- **Metrics:**
  - top-10 Jaccard;
  - Spearman ρ of the rankings;
  - tie-aware Spearman of absolute weights;
  - top-1 change.
- **Statistics:**
  - **Flow value:** the mean over that flow's candidates.
  - **Paired difference:** LIME − TreeSHAP per flow. For the similarity metrics, a positive difference means LIME's ranking changed less. For top-1 change, a positive difference means LIME's top feature changed more.
  - **Estimates:** the median over flows, with a percentile bootstrap 95% interval over flows (10,000 resamples, `default_rng(2026)`).
- **Primary population:** pairs whose TreeSHAP explanations are numerically reliable, i.e. additivity gap ≤ 1e-2 (amendment v3-A1).
- **Sensitivity analyses:**
  - the within-flow median instead of the mean;
  - all pairs, reliable or not.

## 2. Inputs

| Variant | Flows | Candidates | Unreliable TreeSHAP pairs | Candidates with < 10 non-zero SHAP features | NaN tie-aware Spearman |
|---|---:|---:|---:|---:|---:|
| RF full42 | 263 | 5,939 | 0 | 0 | 0 |
| XGBoost full42 | 263 | 5,939 | 0 | 0 | 0 |
| RF no_ttl39 | 260 | 5,869 | 2 (1 flow) | 0 | 0 |
| XGBoost no_ttl39 | 262 | 5,901 | 0 | 0 | 0 |

Ties of exactly zero SHAP values never entered a top 10. Rank-based and tie-aware Spearman therefore agree to four decimals.

## 3. Primary results

Medians over flows, with bootstrap 95% intervals.

### Top-10 Jaccard (1 = unchanged)

| Variant | LIME | TreeSHAP | Difference (LIME − TreeSHAP) | Flows with difference > 0 / < 0 / = 0 |
|---|---|---|---|---|
| RF full42 | 1.000 (1.000–1.000) | 0.951 (0.927–0.981) | 0.047 (0.011–0.067) | 160 / 13 / 90 |
| XGBoost full42 | 1.000 (1.000–1.000) | 0.858 (0.844–0.870) | 0.130 (0.114–0.142) | 228 / 13 / 22 |
| RF no_ttl39 | 1.000 (1.000–1.000) | 0.952 (0.931–0.965) | 0.043 (0.026–0.064) | 166 / 29 / 65 |
| XGBoost no_ttl39 | 1.000 (1.000–1.000) | 0.899 (0.879–0.909) | 0.096 (0.084–0.107) | 214 / 9 / 39 |

### Spearman ρ (1 = unchanged; the tie-aware version is identical to four decimals)

| Variant | LIME | TreeSHAP | Difference | Flows with difference > 0 / < 0 / = 0 |
|---|---|---|---|---|
| RF full42 | 0.9991 (0.9985–0.9996) | 0.9912 (0.9878–0.9931) | 0.0076 (0.0052–0.0116) | 228 / 35 / 0 |
| XGBoost full42 | 0.9993 (0.9986–0.9997) | 0.9556 (0.9514–0.9589) | 0.0422 (0.0378–0.0470) | 250 / 13 / 0 |
| RF no_ttl39 | 0.9992 (0.9985–0.9995) | 0.9881 (0.9838–0.9907) | 0.0102 (0.0072–0.0132) | 226 / 34 / 0 |
| XGBoost no_ttl39 | 0.9994 (0.9986–0.9997) | 0.9793 (0.9755–0.9822) | 0.0176 (0.0142–0.0212) | 240 / 22 / 0 |

### Top-1 change

- **Medians:** the median flow had no top-1 change for either explainer in any variant (all medians and intervals 0).
- **Flows where the two explainers' top-1 change rates differ:**

| Variant | LIME more / TreeSHAP more | Mean difference |
|---|---|---|
| RF full42 | 0 / 7 | −0.012 |
| XGBoost full42 | 0 / 13 | −0.016 |
| RF no_ttl39 | 50 / 9 | +0.005 |
| XGBoost no_ttl39 | 5 / 15 | −0.024 |

The 50 RF no_ttl39 flows reflect near-tied LIME top features without TTL, as noted in the E0 report.

### Sensitivity analyses

- **All pairs:** including the two unreliable RF no_ttl39 pairs changes no median or interval at the reported precision.
- **Within-flow median:**
  - **Spearman ρ:** the differences stay positive, with intervals excluding 0 in every variant: RF full42 0.0060, XGBoost full42 0.0412, RF no_ttl39 0.0075, XGBoost no_ttl39 0.0147.
  - **Top-10 Jaccard:** the median difference is 0 for both Random Forest variants, because most candidates of a flow change neither top 10. It stays positive for XGBoost: full42 0.182 (0.182–0.182); no_ttl39 0.091 (0–0.182).

### Strata

**By attack category** (Spearman ρ differences, 23–30 flows per category):
- **Positive, with intervals above 0:** every category except Generic, in all four variants.
- **Exception:** Generic, where the median difference is near 0 (−0.007 to +0.010) and the interval includes 0 in all four variants.
- **Largest differences:** Analysis and Reconnaissance.

**By flow type and tier:**
- Differences are positive for both TCP and non-TCP flows.
- All flows are tier 1, so the tier stratum equals the whole sample.

All stratum figures are in `rq5_results.json`.

## 4. Explainer noise (context, exploratory)

LIME is stochastic and TreeSHAP is not. On the unmodified flows, LIME's own seed-to-seed similarity (median over flows of the mean over six held-out seed pairs) is well below 1:

| Variant | Top-10 Jaccard | Spearman ρ |
|---|---|---|
| RF full42 | 0.848 | 0.883 |
| XGBoost full42 | 0.610 | 0.677 |
| RF no_ttl39 | 0.909 | 0.842 |
| XGBoost no_ttl39 | 0.649 | 0.698 |

The matched LIME comparison holds the seed fixed, so this noise largely cancels.

## 5. Interpretation

**H4 is supported descriptively.**
- Under identical `physical_v1` candidates, TreeSHAP's rankings changed more than LIME's same-seed rankings, in all four variants.
- The median paired differences in top-10 Jaccard and Spearman ρ are positive, with bootstrap intervals excluding 0.
- The gap is largest for XGBoost: top-10 Jaccard 0.858 against 1.000 with all 42 features. It is smaller for the Random Forest (0.951 against 1.000).
- Top-1 features rarely changed for either explainer.

**What this does not show:**
- **It does not show that LIME is "more robust" than TreeSHAP.**
  - TreeSHAP is deterministic, so any ranking change is a response to the edited input.
  - LIME's response to these small edits is small compared with its own seed-to-seed variation (section 4).
  - A smaller same-seed LIME change can mean lower sensitivity to the edit, not greater trustworthiness. Faithfulness was not measured.
- **It is not a comparison of D8 and D11 success.** Neither explainer met its success criterion on any E0 candidate. Those criteria use different references and are not compared here.
- **It is not a test.** The intervals are descriptive, and no hypothesis test was predeclared.

## 6. Limitations

- **Scope:** results cover Budget A `physical_v1` edits only (small increases of sbytes and spkts with recomputed derived features), on validation-side flows of the training partition.
- **Not covered:**
  - Budget B was not enumerated;
  - the G4 unconstrained candidates are not part of the predeclared RQ5 analysis;
  - the MLP has no TreeSHAP explanation.
- **TreeSHAP configuration:**
  - TreeSHAP uses one pinned 100-row background; for XGBoost it uses the tree-path-dependent algorithm on the raw log-odds.
  - The protocol's background-resampling sensitivity analysis needs new TreeSHAP computations and was not run (proposal in section 8).
- **Disclosure:**
  - The flow-level specification was fixed after the Nov 18 E0 analysis had reported candidate-level means of the same metrics, and before any flow-level statistic was computed.
  - The direction of the main result was therefore foreseeable from those means; the paired, flow-level medians and intervals are new.

## 7. Independent audit

`experiments/unsw_rq5_audit.py` is separate code: its own vector hash, ranking, Jaccard, Spearman, median and percentile implementations. It ran under the guard on Nov 23, 2026 (`audit.json`, `ok: true`).

| Check | Result |
|---|---|
| A1: input hashes (summaries, noise bands, explanation cache) against the E0 manifest; analysis outputs against the analysis manifest | pass |
| A2: explanation-cache keys stored twice with different weights | 0 |
| A3: E0 candidates rebuilt from the frozen sample and lattice; summary candidate IDs not reproduced | 0 of 23,648 |
| A4: per-candidate RQ5 metrics recomputed from the cached LIME (seeds 22–55) and TreeSHAP weights | 23,648 candidates; 0 values above 1e-9; largest difference 4.4e-16 |
| A5: flow values, medians and bootstrap intervals of the primary analysis recomputed from the A4 values | 0 values above 1e-9; largest difference 3.0e-16 |

**Extent of the audit:**
- **Rechecked:** the primary analysis.
- **Not recomputed independently:** the strata and sensitivity analyses. They use the same code path as the primary analysis.
- **Additional check:** a unit test (`tests/test_rq5_analysis.py`) checks the audit's metric code against the E0 implementation on random explanations with tied zeros.

## 8. Not run: TreeSHAP background sensitivity (needs approval)

**What it would do:** re-explain the E0 originals and candidates with K resampled 100-row TreeSHAP backgrounds, plus interventional XGBoost as a labelled extra configuration, and repeat section 3.

**Decision needed:** the protocol does not fix K or the background seeds. A choice of, for example, K = 5 with seeds 1–5 would have to be approved before running.

**Estimated cost** (readiness timings: RF 0.61–0.69 s per TreeSHAP explanation, XGBoost 0.02 s):
- Random Forest: about 12,300 explanations per background, about 2.2 h per background.
- **Total for K = 5:** about 11–12 h single-process. XGBoost (tree-path-dependent) is negligible; the interventional XGBoost run is unmeasured and estimated at under 2 h.
