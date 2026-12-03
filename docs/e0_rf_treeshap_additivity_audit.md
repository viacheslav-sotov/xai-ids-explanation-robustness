# E0 Budget A: TreeSHAP additivity audit (RF and XGBoost)

**Date:** Nov 18, 2026 · **Context:** E0 Budget A execution 2 (`results/v3_runs_e0/e0_budgetA_20261118_145439`) stopped at 12:30:40 in `random_forest_no_ttl39`. This audit supports protocol amendment **v3-A1** (post-start, not predeclared).

## 1. The failure

```
shap.utils._exceptions.ExplainerError: Additivity check failed in TreeExplainer! ... the sum of the SHAP values was 0.140000,
while the model output was 0.127500.
```

- The message reports the **benign** class.
- On the attack-class (probability) scale used by the project, the same row has SHAP sum 0.8600 against `predict_proba` 0.8725, a gap of **0.0125**. That is 5 of the forest's 400 tree votes.
- Rows: two Budget-A candidates of flow 101015, `101015:168c544fd23c9b24` and `101015:6821e469a3e4cd76`.
- The audit reproduces both scales exactly:
  - benign: SHAP 0.1400000034 vs model 0.1275;
  - attack: 0.8600 vs 0.8725.

## 2. Mechanism

- **scikit-learn** routes a row by comparing `float32(x)` with the split threshold stored as a float64. Thresholds are midpoints between neighbouring training values, so they are often not representable in float32.
- **TreeSHAP** traverses the same trees with the threshold rounded to float32. When `float32(x)` equals the float32-rounded threshold, the comparison flips and the row goes down the other branch.
- **Example (the failing rows):** `sinpkt = 0.006`, `float32(0.006) = 0.0060000000522`, threshold `0.0059999998193` → `float32(threshold) = 0.0060000000522`. scikit-learn goes right; SHAP goes left. This happens in 6 of the 400 trees.
- **Features involved in every affected row:** `sload`, `dur`, `sinpkt`. These values occur naturally in the data (for example `dur = 6e-6`), so originals are affected too, not only edited candidates.

**Test of the mechanism (hypothesis H):** the SHAP sum should equal the prediction of the same forest with every threshold rounded to float32.
- Maximum |SHAP sum − float32-threshold forest| over all checked rows: **1.5e-8** (full42, 59 rows) and **7.1e-9** (no_ttl39, 819 rows).
- Rows **without** a threshold flip have gaps of at most 1.8e-8 (full42) and 1.1e-8 (no_ttl39).
- **No row with a gap above 1e-6 lacks a threshold flip**, so no other cause is present in these data. This is an empirical finding for these two models and this lattice. It does not show that every additivity failure has this cause, which is why the amendment flags by gap value, not by cause.
- SHAP's own internal model prediction equals scikit-learn's to 1e-14. The difference therefore lies only in the traversal used for the SHAP values.

## 3. Audit of every RF row the run explains

Scope:
- Every original of a detected flow, and every detected candidate of it, that E0 explains with TreeSHAP.
- Gaps are the ones the run recorded. For the 771 no_ttl39 rows the run never reached, the audit computed them, with values identical to what the run would compute.

| | RF full42 | RF no_ttl39 |
|---|---|---|
| Rows | 6,202 (all recorded by the run) | 6,129 (5,358 recorded + 771 computed) |
| Rows where float32 thresholds change the forest's output | 19 | 20 |
| Gap > 1e-4 | 19 (1 original, 18 candidates) | 20 (2 originals, 18 candidates) |
| Gap > 1e-3 | 11 | 20 |
| Gap > 1e-2 (unreliable under v3-A1) | **0** | **2** (candidates of flow 101015) |
| Maximum gap | 0.0060 (flow 141761 candidates) | 0.0125 (flow 101015 candidates) |
| Originals above 1e-2 | 0 | 0 |

- **Full42 consistency:** the run's own summary for RF full42 reported 19 rows above 1e-4 with a maximum of 0.006, identical to this audit.
- **Affected originals:**
  - 112351 (full42, gap 1.0e-3);
  - 101015 (no_ttl39, 5.0e-3);
  - 103683 (no_ttl39, 2.5e-3).

  All are below 1e-2, so these flows' explanations stay reliable under v3-A1, but they appear among the limitations.
- **Output scale:** probability of the attack class, `predict_proba[:, 1]`. The base value is the mean prediction over the 100 pinned background rows.

## 4. XGBoost (for completeness)

After the earlier correction (protocol change_log, commit `fe2e0da`), XGBoost TreeSHAP is checked against the booster's raw margin. Its sums equal the margin within 7.3e-6 (full42) and 1.0e-5 (no_ttl39) on the rows checked, including the 40 rows with the largest float32-logit discrepancy.

## 5. What this means for the results

- **D11 under v3-A1:** in RF no_ttl39, the D11 pairs of the 2 unreliable candidate explanations are indeterminate. Both are candidate-only, since the original of flow 101015 has a gap of 5e-3 and stays reliable. Flow 101015 keeps all its other pairs. Whether those 2 pairs would have been D11 successes unamended is recorded in `shap_success_unamended`.
- **No other D11 pair in either RF variant is affected at the 1e-2 threshold.**
- **Below 1e-2:** in 39 RF explanations (19 full42, 20 no_ttl39), TreeSHAP describes a forest that differs from the deployed one in 1–6 of 400 trees. Their gaps are reported, and they are listed as a limitation.

## Sources

The diagnostic scripts and outputs are in `Claude outputs/e0_diag/`, kept local and outside Git:
- `e0_diag_rf_audit.py`, `rf_additivity_audit.json`, `rf_additivity_audit_rows.csv`: the full audit, with per-row diverging nodes, features, values and thresholds;
- `e0_diag_rf_paths_v2.py`: the initial screen;
- `e0_diag_xgb_additivity.py`: the XGBoost diagnosis.
