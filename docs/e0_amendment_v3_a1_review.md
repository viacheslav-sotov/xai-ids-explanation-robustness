# E0 Budget A: amendment v3-A1, for approval before execution 3

**Date:** Nov 18, 2026 · **Status:** prepared and tested. **Execution 3 has not been started.**

## 1. Events so far (all records preserved unchanged)

| # | Time (local) | Run | Event | Cause | Cache at stop |
|---|---|---|---|---|---|
| 1 | 07:31:31 | execution 1 `e0_budgetA_20261118_091053` | `PermissionError` on cache append | my monitoring opened the cache with a sharing mode that blocks writers; the laptop had also slept (keep-awake bug) | 60,721 lines, `698fe1e4…` |
| 2 | 08:06:53 | execution 1, resume 1 | same `PermissionError` | same monitoring | 61,650 lines, `b0cd0ec6…` |
| — | 08:08 | execution 1, resume 2 | resumed (61,650 reused) | | |
| 3 | 08:26:35 | execution 1, resume 2 | `ValueError: xgboost: SHAP additivity gap 1.55e-02 > 0.01` (predeclared abort) | XGBoost reference log(p/(1-p)) from float32 probabilities, imprecise near p = 1 | 69,558 lines, `5821e9b5…` |
| — | 08:54 | execution 2 `e0_budgetA_20261118_145439` | new run, change_log fix (commit `fe2e0da`); seeded with 68,222 entries (XGBoost TreeSHAP recomputed) | | |
| 4 | 12:30:40 | execution 2 | shap `ExplainerError` (SHAP 0.140 vs model 0.1275, benign class) | float32-rounded split thresholds in SHAP's traversal; see `docs/e0_rf_treeshap_additivity_audit.md` | 141,477 lines, `7a1b699f…` |

After each stop:
- the keep-awake helper restored your AC settings (verified: sleep 4 h, hibernate 15 min, battery unchanged);
- the cache was verified only after the writer had exited: all lines parse, with no duplicate keys.

**Execution 2 at its stop:**
- complete: RF full42, XGBoost full42 and MLP full42;
- RF no_ttl39: LIME complete, TreeSHAP 5,358 of 6,129.

## 2. Numerical diagnosis and affected-row audit

The full write-up is `docs/e0_rf_treeshap_additivity_audit.md`. In short:
- **Output scale:** RF attack-class probability.
- **Mechanism:** SHAP explains the forest with float32-rounded split thresholds. Its sum equals that forest within 1.5e-8 on every checked row.
- **Cause:** no gap above 1e-6 lacks a threshold flip, so no other cause appears in these data.

| | RF full42 | RF no_ttl39 |
|---|---|---|
| Rows audited | 6,202 | 6,129 |
| Gap > 1e-4 / > 1e-3 / > 1e-2 | 19 / 11 / 0 | 20 / 20 / **2** |
| Originals > 1e-4 / > 1e-2 | 1 / 0 | 2 / 0 |
| Max gap | 0.0060 | 0.0125 |

**Answer to your point 8:**
- **Rows affected at 1e-2:** only candidate explanations, namely 2 candidates of flow 101015 in RF no_ttl39. No original is unreliable, in any variant.
- **What changes:** exactly 2 D11 pairs become indeterminate, both "candidate only".
- **Flow 101015:** keeps all its other pairs. Its flow-level D11 result is decided on the reliable pairs, and the 2 indeterminate pairs are reported next to it.
- **No other flow's D11 conclusion can change.**
- **XGBoost:** after the margin correction, no explanation exceeds 1e-5.
- **Below 1e-2:** 39 RF explanations (19 full42, 20 no_ttl39, including 3 originals) describe a forest that differs in 1–6 of 400 trees. They are kept, counted and listed as a limitation.

## 3. Exact protocol amendment (`experiments/step6_protocol_v3.json` → `protocol_amendments[0]`)

- **id:** `v3-A1`.
- **type:** "POST-START AMENDMENT. Not a predeclared rule: adopted after E0 Budget A had started and after results for random_forest_full42, xgboost_full42 and mlp_full42 (and random_forest_no_ttl39 LIME) existed."
- **Rule:**
  - **Reliability threshold:** 1e-2, unchanged. It applies to |sum(SHAP) + base − deployed model output|, on the probability scale for RF and the raw log-odds margin for XGBoost.
  - **Indeterminate pairs:** a D11 pair is indeterminate if either TreeSHAP explanation exceeds the threshold. Indeterminate pairs count neither as successes nor as failures.
  - **Denominators:** unchanged. Per variant, the report gives:
    - the number of indeterminate pairs;
    - the number of flows with an indeterminate pair;
    - the number of flows whose pairs are all indeterminate.
  - **Gap counts:** above 1e-4, 1e-3 and 1e-2, separately for originals and candidates.
  - **Transparency:** the unamended D11 flag is kept as `shap_success_unamended`.
  - **Abort:** a single unreliable explanation no longer aborts the run. SHAP's built-in check is disabled because it compares against the library's own float32-threshold model. The project's own check against the deployed model is kept.
- **Unchanged:**
  - the D8, D11 and D14 definitions;
  - all LIME explanations and results;
  - seeds, budgets, the physical_v1 policy, models, sample and split;
  - the 1e-2 value;
  - all TreeSHAP values.
- **Execution:** a new run identity (`e0_version` 2; header field `protocol_amendments: ["v3-A1"]`). Executions 1 and 2 are listed as preserved records.

## 4. Code changes (committed locally with this document, on top of `fe2e0da`)

- **`src/unsw/v3_explain.py`:**
  - `shap_weights(..., on_excess="raise"|"flag")`; the default is still `raise`.
  - The SHAP library's own check is disabled.
  - `ADDITIVITY_LEVELS = (1e-4, 1e-3, 1e-2)`.
- **`experiments/unsw_v3_e0.py`:**
  - `E0_VERSION = 2`, and the header records the amendment.
  - TreeSHAP runs with `on_excess="flag"`, storing the gap and `numerically_reliable`.
  - `apply_d11_reliability()` and `d11_reliability_counts()`.
  - `seed_decision()` applies the compatibility rule below.

## 5. Cache-reuse validation (`Claude outputs/e0_diag/seed_check/seed_validation.json`)

**Compatibility rule:**
- **LIME entries:** kept.
- **RF TreeSHAP entries:** kept only with a recorded gap ≤ 1e-2.
- **XGBoost TreeSHAP entries:** kept only if the source run's `v3_explain` measured the gap against the raw margin (`9b862fb1…`, commit `fe2e0da`, or newer).

Entries above 1e-2 cannot be in any cache, because the old code aborted before writing them. The rule still checks for them.

**Validation:**
- **Source:** execution 2's cache, `7a1b699f…`, verified unchanged before and after.
- **Entries:** all 141,477 are compatible and all match a key the runner will request, with 0 unused.
- **The key check used the runner's own functions.**

| Variant | LIME reused / planned | TreeSHAP reused / planned | To compute |
|---|---|---|---|
| RF full42 | 31,010 / 31,010 | 6,202 / 6,202 (max gap 0.006) | 0 |
| XGBoost full42 | 31,010 / 31,010 | 6,202 / 6,202 (max gap 1.4e-5) | 0 |
| MLP full42 | 31,050 / 31,050 | — | 0 |
| RF no_ttl39 | 30,645 / 30,645 | 5,358 / 6,129 (max gap 0.005) | 771 |
| XGBoost no_ttl39 | 0 / 30,815 | 0 / 6,163 | 36,978 |
| MLP no_ttl39 | 0 / 30,715 | — | 30,715 |
| LR full42 | 0 / 30,565 | — | 30,565 |
| LR no_ttl39 | 0 / 30,640 | — | 30,640 |
| **Total** | | | **129,669** |

## 6. Tests

- **Focused tests:** 33 passed. They include:
  - both RF variants on the real models;
  - the two failing flow-101015 rows: they raise in "raise" mode and are flagged at 0.0125 in "flag" mode;
  - the two largest full42 rows (flow 141761, gap 0.006, still reliable);
  - for both variants, SHAP sum = float32-threshold forest within 1e-6;
  - cache-reuse rules, D11 indeterminate logic, and the amendment's post-start label.
- **Full fast suite:** 395 passed, 0 failed.
- **Exact v1 replays:** 4 of 4 identical.

## 7. Runtime estimate

- **Upper bound:** 2.8 h for the 129,669 new explanations, at the readiness rates. Execution 2 ran faster than those rates.
- **Plus:** a few minutes to rebuild the finished variants' results from the cache.
- **Plus:** any D14 confirmation calls; none so far.

## 8. Exact safe command (after your approval)

```
python experiments/run_guarded.py experiments/unsw_v3_e0.py --budget A --seed-cache results/v3_runs_e0/e0_budgetA_20261118_145439/explanations_cache.jsonl 7a1b699f16aaa35e1ca3ff4b2fd91e8523a2f97d8df8802e8cd2b8a59acd47d8
```

**Safety properties:**
- creates a new directory `results/v3_runs_e0/e0_budgetA_<UTC timestamp>/`;
- refuses if the source hash differs, and refuses `--resume` together with `--seed-cache`;
- records the seeding decisions in `run_config.json`;
- leaves executions 1 and 2 untouched.

**Operation:**
- single process, BelowNormal priority;
- AC sleep and hibernate off, with the keep-awake helper restoring your settings on exit;
- monitoring by process state, `status.json` and file metadata only.
