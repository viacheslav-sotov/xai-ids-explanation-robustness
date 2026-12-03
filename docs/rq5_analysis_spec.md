# RQ5 / H4: matched LIME–TreeSHAP analysis, implementation specification

**Status:** frozen on Nov 23, 2026, before any flow-level RQ5 statistic was computed.
**Protocol basis:** `experiments/step6_protocol_v3.json`, keys `rq5` and `statistics.tests.rq5`, approved as decision D-v3-7 (Nov 18).
**Scope:** this document does not change the protocol. It fixes the implementation details the protocol leaves open.

## 1. What the protocol requires (verbatim)

- **rq5.primary:** "descriptive: per (model, flow, candidate) the same metrics for LIME (mean over held-out seeds) and TreeSHAP, each against its own original (top-10 Jaccard, Spearman, tie-aware Spearman, top-1 change); paired by flow; medians with bootstrap 95% intervals (10,000 resamples, seed 2026)"
- **statistics.tests.rq5:** "paired differences per flow, medians with bootstrap 95% intervals (10,000 resamples, seed 2026), descriptive"
- **statistics.strata:** "results reported by attack category, flow type (TCP/other) and tier"
- **rq5.sensitivity:** "TreeSHAP background resampling (interventional XGBoost as an extra labelled configuration); not a noise threshold". This needs new TreeSHAP computations and is **not part of this analysis** (section 7).

## 2. Inputs (no new explanations)

**Source:** the per-candidate metrics were computed during E0 by `src.unsw.v3_explain.rq5_matched`, the function the protocol names for RQ5.

**Run:** E0 Budget A final run `results/v3_runs_e0/e0_budgetA_20261118_204015` (complete; covered by `analysis_budgetA/run_file_manifest.json`).

**Files:**
- `summary_{variant}.csv`: per candidate, the columns `rq5_*`, `shap_pair_reliable`, `sample_position`, `attack_cat`, `is_tcp`, `tier`.
- `noise_bands_{variant}.csv`: held-out LIME seed-noise band of each original. Used for the context in section 5 only.
- `explanations_cache.jsonl`: the raw LIME and TreeSHAP weights. Used by the independent audit only.

**Variants:** the four with TreeSHAP: `random_forest_full42`, `xgboost_full42`, `random_forest_no_ttl39`, `xgboost_no_ttl39`. The MLP and Logistic Regression have no TreeSHAP explanation and are outside RQ5.

**Integrity checks before any computation:**
- every input file's SHA-256 must equal the E0 file manifest;
- the official test file is not read; the analysis runs under `experiments/run_guarded.py`.

## 3. Per-candidate metrics (as stored, not recomputed in the analysis)

**How each explainer's change is measured:**
- **LIME:** mean over held-out seeds 22, 33, 44 and 55. The original and the candidate are explained with the same seed, then compared.
- **TreeSHAP:** deterministic; one comparison of the candidate with the original.

**Metrics, with the paired difference used for each:**

| Metric | Paired difference (LIME − TreeSHAP) | Reading |
|---|---|---|
| top-10 Jaccard | `rq5_top10_jaccard_diff` | > 0: LIME's ranking changed less |
| Spearman ρ of ranks (ties by feature name) | `rq5_spearman_rho_diff` | > 0: LIME's ranking changed less |
| tie-aware Spearman of absolute weights | `rq5_spearman_abs_tieaware_diff` | > 0: LIME's ranking changed less |
| top-1 change, i.e. 1 − top-1 agreement (for LIME, the fraction of the 4 seeds whose top feature changed) | `rq5_lime_top1_changed − rq5_shap_top1_changed` | > 0: LIME's top feature changed more often |

## 4. Statistics, all descriptive

**Unit:** the flow.
- A flow's value for a metric is the **mean over its evaluated candidates**, computed separately for LIME, for TreeSHAP and for the paired difference.
- Candidates a variant no longer detects were never explained (E0 Rule D) and do not enter.
- **Sensitivity:** the within-flow **median** instead of the mean.

**Primary population: pairs with reliable TreeSHAP.**
- Only pairs with `shap_pair_reliable == True` enter, i.e. both TreeSHAP explanations have an additivity gap ≤ 1e-2 (amendment v3-A1).
- **Sensitivity:** all pairs.
- Counts of excluded pairs and affected flows are reported.

**Tie-aware Spearman values that are NaN** (a constant explanation) are excluded from that metric only, and their count is reported.

**Estimates and intervals:** for each variant and metric:
- The estimates are the median over flows of the LIME value, of the TreeSHAP value and of the paired difference.
- **95% interval:** percentile bootstrap over flows.
  - `rng = numpy.random.default_rng(2026)`, created anew for each variant.
  - `idx = rng.integers(0, n_flows, size=(10000, n_flows))`, drawn once per variant and shared by all metrics and statistics of that variant.
  - The interval bounds are the 2.5th and 97.5th percentiles (`numpy.percentile`, linear) of the 10,000 resampled medians.
- **Also reported:**
  - the number of flows with a difference > 0, < 0 and = 0 (|d| < 1e-12);
  - the mean over flows, for information.

**Strata:** the same statistics by attack category, flow type (TCP/other) and tier.
- Each stratum is bootstrapped with its own `default_rng(2026)`.
- Intervals are reported only for strata with at least 10 flows; smaller strata show the median and n only.

**Ties in TreeSHAP rankings:**
- The analysis reports the number of candidates whose original or candidate TreeSHAP explanation has fewer than 10 non-zero features, i.e. where name-ordered ties enter the top 10.
- The tie-aware Spearman is the metric that does not depend on tie order.

## 5. Explainer noise (context, labelled exploratory)

**Why context is needed:**
- LIME is stochastic; TreeSHAP has no seed noise.
- A metric of LIME change measured with common seeds is therefore not on the same footing as TreeSHAP's deterministic change.

**What is reported, per variant:**
- The median over flows of LIME's seed-to-seed similarity on the original: the mean top-10 Jaccard and mean Spearman ρ over the six held-out seed pairs, from `noise_bands_*.csv`.
- This sits beside the LIME and TreeSHAP change medians.

**What it is not:** a threshold, and it changes no result.

## 6. What is not done

- **D8 and D11 success rates are not compared.** Their thresholds have different references: LIME's own seed noise for D8, and the original's SHAP–LIME disagreement for D11.
- **No hypothesis test.**
- **H4 is read only descriptively:** do the distributions of ranking change differ under matched candidates, and in which direction?
- **No claim that one explainer is "more robust".** A larger TreeSHAP change on an edited input can reflect a faithful response to the edit, not fragility.
- **No new explanation and no change to E0.**

## 7. Not in this analysis: TreeSHAP background sensitivity

The protocol also lists a sensitivity analysis: resampled TreeSHAP backgrounds, and interventional XGBoost as an extra labelled configuration. It requires new TreeSHAP computations and is proposed separately; it will not be run without approval.

## 8. Disclosure

**Already reported:** the Nov 18 E0 analysis (`analysis_budgetA/analysis.json`, key `rq5`; E0 report §6) gave candidate-level means of these metrics, without flow pairing or intervals.

**Fixed afterwards:** this specification was written after those means were known, and before any flow-level median, paired difference or bootstrap interval was computed.

## 9. Outputs and audit

**Analysis:**
- Script: `experiments/unsw_rq5_analysis.py`.
- Outputs, in `results/v3_runs_rq5/rq5_<UTC stamp>/`: `rq5_results.json`, `flow_level_<variant>.csv`, `manifest.json`.

**Independent audit (`experiments/unsw_rq5_audit.py`, separate code):**
1. Verify the input hashes.
2. Rebuild the E0 candidates, look up their LIME and TreeSHAP weights in the explanation cache, and recompute every per-candidate RQ5 metric with an independent implementation. All must agree with the stored values within 1e-9.
3. Recompute the flow-level values, medians and bootstrap intervals with separate code. All must agree within 1e-12.
4. Check the cache for keys with conflicting content.
