# P2: chronological, detection-only robustness study (within the Feb 18 capture) — results

**Date:** Nov 20, 2026.

**Protocol:** `docs/validation_protocols_v1.md`, P2 with the prospective correction C-P2 (commit `9776c18`). Approved Nov 20 (V-3, V-5, V-7); P2 started after P1 was committed (`846f96e`).

**Runner:** `experiments/unsw_p2_chrono.py`. Audit: `experiments/unsw_p2_chrono_audit.py`.

**Run:** `results/v3_validation/p2_chrono/p2_20261120_113113/`
- The selection was frozen and committed (`1e77d9d`) **before any model was fitted**.
- Metrics: `metrics.json`; manifests: `build_manifest.json` and `fit_manifest.json`; audits: `audit_selection.json` and `audit.json`.
- Per-row predictions are hashed in `fit_manifest.json` and kept outside Git.

> **What P2 is and is not.**
> - **A separate within-capture temporal study.** It is built from the raw records `UNSW-NB15_1..4.csv`, which contain the records of both official partitions, including the official-test records. Its later time block is its own test set.
> - **Not an independent test of the pinned P1 models.** P2 refits the eight frozen model configurations on new samples; the pinned models are not used.
> - **The official test file was not opened.** The guard was active in every P2 process.
> - **Kept apart from P1:** P2 results are not pooled with P1, nor compared with it as if they came from the same test set.

## 1. Pre-flight

**P1 frozen:** the P1 metrics, manifest, audit and report are committed and unchanged since `846f96e`. Both row-level files still match their manifest hashes.

**Raw source identity (SHA-256):**

| File | SHA-256 |
|---|---|
| `UNSW-NB15_1.csv` | `7d851bbe…` |
| `UNSW-NB15_2.csv` | `6130ad02…` |
| `UNSW-NB15_3.csv` | `ae990a96…` |
| `UNSW-NB15_4.csv` | `cdf56369…` |
| `NUSW-NB15_features.csv` | `c55f19cc…` |

The raw files hold 2,540,047 records. Their hashes are recorded in the build manifest and were re-checked by the fit step and by the audit.

**Mapping and feature types:**
- WS1b renames, category cleaning, the three blank-affected features filled with 0, and `rate` rebuilt with the verified formula.
- Every feature is cast to the official training partition's dtype; casting stops if a value is not exactly representable. No stop occurred.

**Mapping check (the predeclared stop rule):**
- **Rows checked:** the 75,087 training-partition rows that link to exactly one raw record, the same count as WS1b.
- **Result:** all 42 features, the label and the category agree on **100%** of these rows. The threshold was 99.9%, so the check passed.
- **Agreement rule** (fixed in the runner before the check): categorical values equal; numeric values within numpy `isclose`, rtol 1e-6 and atol 1e-6.
- **Exact equality** holds for every feature except `rate`, which is rebuilt in floating point. Its exact-equality share is 0.007%, but it agrees within the tolerance on 100% of rows.
- **Note:** before filling, WS1b had measured 1.5–22% agreement for `is_ftp_login`, `ct_ftp_cmd` and `ct_flw_http_mthd`. After filling with 0 they agree on 100% of the linked rows.

**Model configurations and seeds:**
- Each model is `sklearn.base.clone` of the pinned model's pipeline, so its hyperparameters and `random_state` are identical. The hash of every configuration's parameters equals the pinned model's (checked by the audit).
- Seeds:

| Use | Seed |
|---|---|
| T sample | 8201 |
| R group shuffle | 8202 |
| R partial group | 8203 |
| R test subsample | 8204 |
| Bootstrap | 8203 |

## 2. The frozen selection (C-P2)

| Step | Result |
|---|---|
| Feb 18 records (after the largest Stime gap) | 1,452,844 |
| Removed: label-conflicting duplicate groups | 1,738 rows |
| Span; cut t_c = start + 0.8 × span | 00:23:28–12:21:09 UTC; **t_c = 09:57:36.8 UTC** |
| Eligible earlier block E (normal / attack) | 905,457 / 238,178 |
| Eligible later block L, after removing 47,789 records whose vector occurs in E | 217,524 / 42,158 |
| Row share of E among the eligible rows | 81.5%. The time cut does not give 80% of rows, which is why block sizes were fixed by row count in C-P2 |
| Feasibility | no reduction needed |
| **T_train** (from E) | 140,272 = 44,800 normal + 95,472 attack |
| **T_test** (from L) | 35,069 = 11,200 normal + 23,869 attack |
| **R_train** (grouped random, from the T pool) | 140,272 = 44,800 + 95,472. Size and label counts exactly match T_train |
| **R_test** | 35,034 = 11,200 + 23,834. The attack side is 35 rows short of T_test, because 35 attack rows of the one cut group were discarded to keep vectors isolated. This is reported, as the protocol requires |

**Attack-category allocation** (largest remainder, in proportion to each block's eligible attack mix):

| Category | T_train | T_test |
|---|---|---|
| Generic | 66,187 | 14,846 |
| Exploits | 12,868 | 3,848 |
| Fuzzers | 5,792 | 2,186 |
| DoS | 4,966 | 1,438 |
| Reconnaissance | 3,936 | 994 |
| Analysis | 697 | 213 |
| Backdoor | 568 | 194 |
| Shellcode | 409 | 135 |
| Worms | 49 | 15 |

R's category composition differs from T's and is reported, not matched (for example, R_test has 16,690 Generic rows).

**Independent selection audit** (`audit_selection.json`, separate code, run before fitting): all 24 checks pass.
- t_c, the Feb 18 count, the conflict removals and the cross-cut removals all equal the manifest.
- Every T_train record starts before t_c, and every T_test record at or after it.
- No selected record is in a conflicting group.
- Label counts and category allocations equal the targets.
- IDs and feature vectors are disjoint between T_train and T_test, and between R_train and R_test.
- R_train equals T_train in size and label counts.
- The T sample and the R selection are reproduced exactly.

## 3. Results

**Abbreviations:** **T** is the chronological condition (train on the earlier block, test on the later one). **R** is the grouped-random comparison, with the same training size and labels. 95% intervals: bootstrap for F1 and AUC, Wilson for rates. Threshold 0.5.

| Model | Features | F1 T | F1 R | Recall % T / R | FPR % T / R | ROC-AUC T / R |
|---|---|---|---|---|---|---|
| Random Forest | full42 | 0.9945 (0.9938–0.9951) | 0.9945 (0.9939–0.9952) | 99.9 / 99.9 | 2.1 (1.9–2.4) / 2.1 (1.9–2.4) | 0.9992 / 0.9994 |
| Random Forest | no_ttl39 | 0.9941 (0.9935–0.9948) | 0.9943 (0.9936–0.9950) | 99.8 / 99.8 | 2.1 / 2.1 | 0.9991 / 0.9994 |
| XGBoost | full42 | 0.9934 (0.9927–0.9941) | 0.9940 (0.9933–0.9947) | 99.6 / 99.8 | 2.0 / 2.0 | 0.9992 / 0.9995 |
| XGBoost | no_ttl39 | 0.9936 (0.9928–0.9943) | 0.9942 (0.9935–0.9949) | 99.7 / 99.8 | 2.1 / 2.1 | 0.9991 / 0.9995 |
| MLP | full42 | 0.9947 (0.9940–0.9953) | 0.9946 (0.9940–0.9952) | 100.0 / 100.0 | 2.2 / 2.3 | 0.9989 / 0.9992 |
| MLP | no_ttl39 | 0.9943 (0.9936–0.9949) | 0.9942 (0.9935–0.9948) | 99.9 / 99.9 | 2.3 / 2.4 | 0.9987 / 0.9992 |
| Logistic Regression | full42 | 0.9937 (0.9930–0.9944) | 0.9940 (0.9933–0.9947) | 99.8 / 99.9 | 2.2 / 2.2 | 0.9987 / 0.9990 |
| Logistic Regression | no_ttl39 | **0.9680** (0.9664–0.9695) | **0.9589** (0.9571–0.9607) | 98.0 / 98.7 | **9.5** (8.9–10.0) / **15.3** (14.6–16.0) | 0.9774 / 0.9771 |

**Confusion matrices** for T (TP / FN / FP / TN of 23,869 attacks and 11,200 normals):

| Model | Confusion (T) |
|---|---|
| RF full42 | 23,843 / 26 / 239 / 10,961 |
| RF no_ttl39 | 23,826 / 43 / 238 / 10,962 |
| XGB full42 | 23,780 / 89 / 227 / 10,973 |
| XGB no_ttl39 | 23,792 / 77 / 231 / 10,969 |
| MLP full42 | 23,863 / 6 / 250 / 10,950 |
| MLP no_ttl39 | 23,852 / 17 / 258 / 10,942 |
| LR full42 | 23,818 / 51 / 251 / 10,949 |
| LR no_ttl39 | 23,382 / 487 / 1,061 / 10,139 |

The R confusion matrices are in `metrics.json`.

**T − R** (independent bootstrap of the two test sets, 95%):

| Model | Features | Δ F1 | Δ Recall (points) | Δ FPR (points) |
|---|---|---|---|---|
| Random Forest | full42 | −0.0001 (−0.0010 to +0.0009) | −0.00 (−0.06 to +0.05) | +0.03 (−0.34 to +0.40) |
| Random Forest | no_ttl39 | −0.0002 (−0.0011 to +0.0008) | −0.03 (−0.10 to +0.04) | +0.01 (−0.35 to +0.38) |
| XGBoost | full42 | −0.0006 (−0.0016 to +0.0004) | −0.13 (−0.22 to −0.03) | −0.01 (−0.37 to +0.36) |
| XGBoost | no_ttl39 | −0.0006 (−0.0016 to +0.0004) | −0.15 (−0.24 to −0.06) | −0.05 (−0.43 to +0.31) |
| MLP | full42 | +0.0000 (−0.0009 to +0.0009) | −0.01 (−0.03 to +0.02) | −0.04 (−0.42 to +0.34) |
| MLP | no_ttl39 | +0.0001 (−0.0008 to +0.0010) | −0.01 (−0.06 to +0.03) | −0.07 (−0.45 to +0.32) |
| Logistic Regression | full42 | −0.0003 (−0.0013 to +0.0006) | −0.07 (−0.15 to +0.00) | −0.01 (−0.39 to +0.38) |
| Logistic Regression | no_ttl39 | +0.0090 (+0.0066 to +0.0112) | −0.77 (−1.01 to −0.56) | −5.82 (−6.69 to −4.98) |

**Recall per category** on T_test (%):

| Category | n | RF full42 | RF no_ttl39 | XGB full42 | XGB no_ttl39 | MLP full42 | MLP no_ttl39 | LR full42 | LR no_ttl39 |
|---|---|---|---|---|---|---|---|---|---|
| Analysis | 213 | 98.1 | 98.6 | 95.3 | 94.8 | 100.0 | 100.0 | 100.0 | 98.6 |
| Backdoor | 194 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.9 | 97.4 |
| DoS | 1,438 | 99.9 | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 | 99.2 | 97.4 |
| Exploits | 3,848 | 100.0 | 100.0 | 99.8 | 99.8 | 100.0 | 99.9 | 99.6 | 95.5 |
| Fuzzers | 2,186 | 99.1 | 98.4 | 96.8 | 97.6 | 99.9 | 99.5 | 99.6 | 89.8 |
| Generic | 14,846 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 |
| Reconnaissance | 994 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.8 | 99.8 | 99.3 |
| Shellcode | 135 | 100.0 | 100.0 | 100.0 | 100.0 | 99.3 | 100.0 | 99.3 | 99.3 |
| Worms | 15 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.3 | 86.7 |

The R-condition category recalls are in `metrics.json`. The small categories (Worms n = 15, Shellcode, Backdoor, Analysis) have wide intervals.

## 4. Interpretation (descriptive; no test was predeclared)

**No measurable temporal degradation within the Feb 18 capture.**
- Training on the first 80% of the time span and testing on the last 20% gives practically the same detection as a grouped-random split of the same records: |Δ F1| ≤ 0.0006 for the three principal models and for full42 Logistic Regression, with every interval including 0.
- The only interval that excludes 0 for a principal model is XGBoost's recall, 0.13–0.15 points lower under T.
- The no_ttl39 Logistic Regression reference is the exception. It is weaker under both conditions, and better under T (FPR 9.5% against 15.3%).

**What this does not show:**
- **No robustness to real temporal shift.** The two blocks come from one 12-hour capture with the same testbed and traffic generator. Within that capture, time order alone does not hurt these models.
- **No explanation of P1.** P2's high scores (F1 ≈ 0.99, FPR ≈ 2%) contrast sharply with the official-test results (F1 0.84–0.89, FPR 27–39%). P2 therefore does **not** reproduce P1's false-alarm problem, and suggests that the official test partition differs from the training partition in more than within-day time order.
- **Possible explanations, untested hypotheses only:**
  - the composition and sampling of the official partitions;
  - the share of each capture day in the official test partition;
  - P2's sampling, which takes the Feb 18 attack mix (dominated by Generic) and keeps within-block duplicates.

  A descriptive check of the P1 rows against the raw records would test the day-share explanation. It would use the stored P1 feature vectors (decision V-4) and needs separate approval (O-2).
- **No comparison with the pinned P1 models.** P2's models are refits, and its test blocks overlap the official partitions' source records.

## 5. Integrity and reproducibility

- **Official test file:** not opened. Every process ran under the guard, and no P1 file was modified.
- **First build attempt:** it crashed in the R step because of an implementation bug (a group-key type conversion), **before any selection was written or seen**. Its log is kept in `p2_20261120_112733_crashed_before_selection/`. The fix changed only how the key list is shuffled with seed 8202. The rule did not change.
- **Frozen before fitting:** the selection, manifest and selection audit were committed in `1e77d9d`. The fit step verified the manifest, selection and raw-file hashes before fitting.
- **Fit time:** 16 fits in about 14 minutes, plus the bootstrap.
- **Independent audit of the fit outputs** (`audit.json`): **all checks pass.**
  - the selection checks were repeated, and the row-level IDs match the frozen selection;
  - the metrics and row-level hashes match;
  - all 8 refitted configurations equal the pinned models' hyperparameters;
  - every point endpoint, Wilson interval and category recall was recomputed with scikit-learn: 0 mismatches;
  - all bootstrap intervals, including T − R, were recomputed with scikit-learn metrics: 0 mismatches.
