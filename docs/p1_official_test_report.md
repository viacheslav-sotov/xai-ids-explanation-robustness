# P1: single predeclared evaluation on the official UNSW-NB15 test partition — results

**Date:** Nov 20, 2026, run 05:00:56–05:02:15 (America/Chicago).

**Protocol:** `docs/validation_protocols_v1.md`, P1, approved with V-1, V-2 and V-4; final go given Nov 20, 05:00. Readiness record: `docs/p1_readiness.md` (commit `c9dd316`).

**Runner:** `experiments/unsw_v3_official_test.py`, SHA-256 `5bae6861…`, unchanged since `c9dd316`.

**Run folder:** `results/v3_official_test/official_20261120_110058/`
- **Committed:** `metrics.json` (`169aab21…`), `manifest.json`, `audit.json`, `run.log`.
- **Kept outside Git:** `rowlevel/predictions.csv.gz` (`6af07153…`) and `rowlevel/feature_vectors.csv.gz` (`1ac3d712…`), as decided under V-4.

> **This is the single use of the official test partition.**
> - The file was opened once (one open counted), its SHA-256 matched the frozen value `734fe664…0a559` before parsing, and the guard locked it immediately afterwards.
> - All eight pinned models were evaluated at the frozen threshold of 0.5. Nothing was tuned, excluded, replaced or selected.
> - Every number below is reported as computed, including the large drop from the development estimates.

## 1. Data and preprocessing checks

**Composition:** 82,332 rows: 45,332 attacks and 37,000 normal flows (55.1% attack). The official training partition is 68.1% attack.

**Attack categories:**

| Category | Rows |
|---|---|
| Generic | 18,871 |
| Exploits | 11,132 |
| Fuzzers | 6,062 |
| DoS | 4,089 |
| Reconnaissance | 3,496 |
| Analysis | 677 |
| Backdoor | 583 |
| Shellcode | 378 |
| Worms | 44 |

**Checks:**
- **dtypes:** every feature dtype equals the training dtype; no cast was needed.
- **Unseen categorical values:** 5 rows with `state` values `ACC` or `CLO`, which do not occur on the v3 training side; none for `proto` or `service`. The models' one-hot encoders ignore them, as predeclared.
- **Label-conflicting duplicate groups inside the test file:** 14 rows, reported and not excluded.
- **Vectors that also occur on the v3 training side:** 6,803 rows (8.3%), of which 5,810 are attacks and 993 normal.

## 2. Primary and secondary endpoints (all eight models)

Each cell gives the point estimate and its 95% interval: a percentile bootstrap (2,000 resamples, seed 8101) for F1 and the AUCs, and Wilson for the rates. Threshold 0.5.

| Model | Features | **F1** (primary) | Precision % | Recall % | FPR % | Accuracy % | Balanced acc. % | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | full42 | **0.8937** (0.8917–0.8956) | 81.6 (81.3–81.9) | 98.8 (98.7–98.9) | 27.3 (26.8–27.8) | 87.1 | 85.7 | 0.9807 (0.9800–0.9813) | 0.9851 (0.9845–0.9856) |
| Random Forest | no_ttl39 | **0.8923** (0.8902–0.8942) | 81.5 (81.2–81.8) | 98.6 (98.5–98.7) | 27.5 (27.0–27.9) | 86.9 | 85.6 | 0.9769 (0.9761–0.9776) | 0.9807 (0.9799–0.9815) |
| XGBoost | full42 | **0.8914** (0.8895–0.8934) | 81.8 (81.4–82.1) | 98.0 (97.9–98.1) | 26.8 (26.4–27.3) | 86.9 | 85.6 | 0.9814 (0.9807–0.9820) | 0.9864 (0.9859–0.9869) |
| XGBoost | no_ttl39 | **0.8913** (0.8893–0.8933) | 81.9 (81.6–82.2) | 97.8 (97.6–97.9) | 26.5 (26.0–26.9) | 86.9 | 85.6 | 0.9809 (0.9803–0.9816) | 0.9862 (0.9857–0.9867) |
| MLP | full42 | **0.8848** (0.8827–0.8869) | 81.4 (81.1–81.7) | 96.9 (96.8–97.1) | 27.2 (26.7–27.6) | 86.1 | 84.9 | 0.9738 (0.9730–0.9746) | 0.9808 (0.9801–0.9815) |
| MLP | no_ttl39 | **0.8814** (0.8793–0.8835) | 81.1 (80.7–81.4) | 96.6 (96.4–96.7) | 27.6 (27.2–28.1) | 85.7 | 84.5 | 0.9701 (0.9692–0.9710) | 0.9774 (0.9767–0.9782) |
| Logistic Regression (reference) | full42 | **0.8502** (0.8479–0.8525) | 75.5 (75.1–75.8) | 97.3 (97.2–97.5) | 38.7 (38.2–39.2) | 81.1 | 79.3 | 0.9555 (0.9543–0.9567) | 0.9657 (0.9644–0.9671) |
| Logistic Regression (reference) | no_ttl39 | **0.8414** (0.8390–0.8439) | 75.0 (74.7–75.4) | 95.8 (95.6–96.0) | 39.1 (38.6–39.6) | 80.1 | 78.3 | 0.9170 (0.9153–0.9187) | 0.9355 (0.9337–0.9372) |

**Confusion matrices** (attack is the positive class; n = 82,332):

| Model | Features | TP | FN | FP | TN |
|---|---|---|---|---|---|
| Random Forest | full42 | 44,779 | 553 | 10,101 | 26,899 |
| Random Forest | no_ttl39 | 44,697 | 635 | 10,160 | 26,840 |
| XGBoost | full42 | 44,429 | 903 | 9,918 | 27,082 |
| XGBoost | no_ttl39 | 44,323 | 1,009 | 9,802 | 27,198 |
| MLP | full42 | 43,940 | 1,392 | 10,053 | 26,947 |
| MLP | no_ttl39 | 43,771 | 1,561 | 10,220 | 26,780 |
| Logistic Regression | full42 | 44,117 | 1,215 | 14,333 | 22,667 |
| Logistic Regression | no_ttl39 | 43,433 | 1,899 | 14,472 | 22,528 |

## 3. Development versus official test (the main negative result)

The development estimate is the mean outer-fold value from the grouped nested CV on the v3 training side, which is the official training partition.

| Model | Features | F1 dev | F1 test | Δ F1 | Recall dev % | Recall test % | FPR dev % | FPR test % | PR-AUC dev | PR-AUC test |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | full42 | 0.9686 | 0.8937 | −0.0749 | 97.8 | 98.8 | 8.9 | **27.3** | 0.9968 | 0.9851 |
| Random Forest | no_ttl39 | 0.9684 | 0.8923 | −0.0761 | 97.8 | 98.6 | 8.9 | **27.5** | 0.9967 | 0.9807 |
| XGBoost | full42 | 0.9699 | 0.8914 | −0.0785 | 97.7 | 98.0 | 7.9 | **26.8** | 0.9971 | 0.9864 |
| XGBoost | no_ttl39 | 0.9693 | 0.8913 | −0.0780 | 97.6 | 97.8 | 8.2 | **26.5** | 0.9969 | 0.9862 |
| MLP | full42 | 0.9620 | 0.8848 | −0.0772 | 97.1 | 96.9 | 10.2 | **27.2** | 0.9955 | 0.9808 |
| MLP | no_ttl39 | 0.9620 | 0.8814 | −0.0806 | 96.9 | 96.6 | 9.7 | **27.6** | 0.9955 | 0.9774 |
| Logistic Regression | full42 | 0.9559 | 0.8502 | −0.1057 | 98.8 | 97.3 | 16.9 | **38.7** | 0.9923 | 0.9657 |
| Logistic Regression | no_ttl39 | 0.9478 | 0.8414 | −0.1064 | 97.7 | 95.8 | 18.1 | **39.1** | 0.9841 | 0.9355 |

**What this shows:**
- **F1 is 0.075–0.106 lower on the official test partition for every model.** The development estimates were clearly optimistic for this partition.
- **The loss is almost entirely in false alarms on normal traffic.**
  - Recall on attacks stays at 95.8–98.8%, about as in development.
  - The false-positive rate roughly triples: from 8–18% to 27–39%. About 10,000 of the 37,000 normal test flows are classified as attacks by each of the tree models and the MLP.
- **Some of the F1 change is prevalence, but not the main part.** F1 and precision depend on the attack share, which is 55% in the test partition against 68% in training. Recall and FPR do not depend on the class mix, and FPR is where the shift occurs.
- **Interpretation:** this pattern is consistent with the normal traffic in the official test partition differing from the normal traffic in the training partition. It does not establish the cause; no cause analysis was predeclared.
- **The ranking of models is unchanged:** RF ≈ XGBoost > MLP > LR. The tree ensembles keep the highest ROC-AUC (0.977–0.981) and PR-AUC, so the scores still rank attacks above normals well. The problem is the 0.5 threshold on this partition, which was not tuned, as specified.

## 4. Results by duplicate status (predeclared secondary endpoint)

Rows are split by whether their 42-feature vector also occurs on the v3 training side: seen rows are 6,803 (8.3%; 5,810 attacks and 993 normals), unseen rows 75,529.

| Model | Features | F1 seen | Recall seen % | FPR seen % (Wilson) | F1 unseen | Recall unseen % | FPR unseen % (Wilson) |
|---|---|---|---|---|---|---|---|
| Random Forest | full42 | 0.9782 | 99.8 | 25.0 (22.4–27.8) | 0.8823 | 98.6 | 27.4 (26.9–27.8) |
| Random Forest | no_ttl39 | 0.9796 | 99.8 | 23.1 (20.5–25.8) | 0.8806 | 98.4 | 27.6 (27.1–28.0) |
| XGBoost | full42 | 0.9779 | 99.8 | 25.4 (22.8–28.2) | 0.8798 | 97.7 | 26.8 (26.4–27.3) |
| XGBoost | no_ttl39 | 0.9816 | 99.9 | 21.1 (18.7–23.8) | 0.8791 | 97.5 | 26.6 (26.2–27.1) |
| MLP | full42 | 0.9812 | 99.9 | 21.7 (19.2–24.3) | 0.8717 | 96.5 | 27.3 (26.9–27.8) |
| MLP | no_ttl39 | 0.9835 | 99.9 | 18.8 (16.5–21.4) | 0.8676 | 96.1 | 27.9 (27.4–28.3) |
| Logistic Regression | full42 | 0.9803 | 99.9 | 22.8 (20.3–25.5) | 0.8334 | 96.9 | 39.2 (38.7–39.7) |
| Logistic Regression | no_ttl39 | 0.9804 | 99.8 | 22.5 (20.0–25.2) | 0.8234 | 95.2 | 39.6 (39.1–40.1) |

**Seen rows:**
- Recall is almost perfect (99.8–99.9%), and F1 is high (0.978–0.984).
- The FPR on the 993 seen normals is nevertheless 19–25%. These are normal test rows whose exact vector exists on the training side.
- **A possible explanation, not analysed:** some of them may carry the attack label in training (cross-partition label conflicts). This was not a predeclared analysis. It can be checked later from the stored outputs alone, if approved.

**Unseen rows (92% of the test):** they carry most of the loss (F1 0.82–0.88).

## 5. Recall per attack category (%)

| Category | n | RF full42 | RF no_ttl39 | XGB full42 | XGB no_ttl39 | MLP full42 | MLP no_ttl39 | LR full42 | LR no_ttl39 |
|---|---|---|---|---|---|---|---|---|---|
| Analysis | 677 | 99.4 | 99.4 | 96.2 | 95.0 | 99.9 | 99.9 | 91.4 | 98.5 |
| Backdoor | 583 | 100.0 | 100.0 | 100.0 | 100.0 | 99.7 | 100.0 | 99.0 | 99.0 |
| DoS | 4,089 | 100.0 | 99.8 | 99.9 | 99.7 | 99.6 | 99.5 | 98.0 | 97.9 |
| Exploits | 11,132 | 99.7 | 99.2 | 99.4 | 99.0 | 99.4 | 98.9 | 94.8 | 95.5 |
| **Fuzzers** | 6,062 | **91.7** | **91.3** | **86.9** | **86.1** | **78.9** | **77.6** | **92.4** | **80.7** |
| Generic | 18,871 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.9 | 99.6 |
| Reconnaissance | 3,496 | 99.9 | 99.9 | 99.9 | 99.8 | 99.5 | 99.2 | 99.6 | 98.6 |
| Shellcode | 378 | 99.5 | 99.5 | 98.7 | 99.2 | 98.7 | 98.7 | 98.7 | 98.7 |
| Worms | 44 | 97.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 97.7 |

**Fuzzers are the only category where recall falls clearly below 95%** for every model. The Wilson intervals are:

| Model | Fuzzers recall, Wilson 95% |
|---|---|
| RF | 90.9–92.3% |
| XGBoost | 85.2–87.7% |
| MLP | 76.5–79.9% |

All other categories stay at or above 91% for every model, and mostly above 98%. Worms (n = 44) has wide intervals.

## 6. TTL comparison (full42 minus no_ttl39, same rows; paired bootstrap 95%)

| Family | Δ F1 | Δ Recall (points) | Δ FPR (points) |
|---|---|---|---|
| Random Forest | +0.0014 (+0.0008 to +0.0021) | +0.18 (+0.12 to +0.25) | −0.16 (−0.32 to −0.01) |
| XGBoost | +0.0001 (−0.0008 to +0.0010) | +0.23 (+0.13 to +0.34) | +0.31 (+0.08 to +0.55) |
| MLP | +0.0034 (+0.0024 to +0.0043) | +0.37 (+0.26 to +0.50) | −0.45 (−0.69 to −0.21) |
| Logistic Regression | +0.0088 (+0.0076 to +0.0099) | +1.51 (+1.31 to +1.71) | −0.38 (−0.56 to −0.19) |

**For the three principal models,** removing the TTL features changes test F1 by at most 0.0034. This confirms on held-out data the development finding that their detection does not depend on TTL. For Logistic Regression the TTL features matter more: F1 changes by 0.009 and ROC-AUC falls from 0.956 to 0.917.

## 7. Audit and integrity

**Single read:**
- one counted attempt to open the official file;
- the hash matched `734fe664…0a559` before parsing;
- the guard was installed immediately after the read;
- the run exited with status 0 after 76.9 s (19.6 s of it preparation before the read).

**Independent audit** (`experiments/unsw_v3_official_test_audit.py`, from the stored row-level outputs only, under the guard; the file was not reopened):
- `metrics.json` and both row-level files match their manifest hashes;
- every point endpoint, confusion matrix, Wilson interval, category recall and duplicate-status split was recomputed with scikit-learn and separate code;
- all bootstrap intervals, including the paired TTL differences, were recomputed with scikit-learn metrics;
- **result:** all checks pass, with 0 point mismatches and 0 bootstrap mismatches over 8 models (`audit.json`; 6.8 min).

**Models:** all eight hashes recorded in the manifest equal the pinned values.

**Earlier experiments:** the E0, G1, G4 and DEF-2 results were not touched.

## 8. Scientific consequences (for the manuscript; P2 not started)

1. **Headline result.** The study's development performance (F1 0.956–0.970) does **not** carry over to the official test partition (F1 0.841–0.894). The drop is driven by false alarms on normal traffic (FPR 27–39%). The paper must report this as the held-out detection result.
2. **Earlier experiments.** The explanation-robustness results (E0, G1, G4, DEF-2) were all obtained on validation-side flows of the training partition, so they are unaffected. Their external validity for traffic like the official test partition's is now a stated limitation, and the high test FPR also means the attack-alert population differs there.
3. **DEF-2.** Its false-alarm guarantee was calibrated on validation-side alerts. With far more false-positive alerts in the test partition, the screen's behaviour there is unknown (decision V-2 excluded it from P1).
4. **Causes.** No cause analysis of the FPR increase was predeclared, and none was run. A descriptive follow-up from the stored outputs, such as the source of the false positives by service and state, or the cross-partition label conflicts among the 993 seen normal rows, would need separate approval.
5. **Next study.** P2 (the chronological study) is the next approved study and has not been started.
