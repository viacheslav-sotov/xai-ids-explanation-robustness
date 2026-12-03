# Historical phase: CSE-CIC-IDS2018 baseline (September 2026)

This folder documents the project's first dataset phase, before it moved to UNSW-NB15.

**Not used by the final results.** None of this code or these outputs feeds the final paper (v5).

**Where the files are:** the scripts and outputs stay at their original locations, listed in Section 9, so that the commit history still matches them. This README is the record of what was done, what was measured and why the project changed datasets.

**How the numbers were checked:**
- **Model results:** every number below comes from a committed result file in this repository.
- **Dataset counts:** taken from the local data files, whose SHA-256 values are given in Section 9. They were re-checked read-only on December 3, 2026; no model was retrained.

## 1. Why CIC-IDS2018 was used first

**What the repository records:** CSE-CIC-IDS2018 was the project's starting dataset. The first commits on September 22, 2026 load it, preprocess it and train a baseline on it:
- `c03fd05`, "Add CIC data preprocessing and logistic regression baseline";
- `a70b0c1`, "Add baseline evaluation metrics and visualizations".

**What it does not record:** a written reason for choosing this dataset over others.

## 2. Subset and attack categories

**File used:** a single CSV, `data/raw/cic.csv` (not in Git).

| Property | Value |
|---|---|
| Size | 1,048,575 rows × 80 columns |
| Features | CICFlowMeter flow features, plus `Timestamp` and `Label` |
| Dates | 1,048,570 rows are timestamped 14 February 2018; 5 Benign rows carry malformed timestamps from January 1970 |
| Label counts | Benign 667,626; FTP-BruteForce 193,360; SSH-Bruteforce 187,589 |

The labels and the date match the 14 February 2018 capture day of CSE-CIC-IDS2018. The subset therefore covers **one day and two attack types**, both brute-force logins: FTP and SSH.

The task was binary:
- `BinaryLabel` = 0 for Benign;
- `BinaryLabel` = 1 for either attack.

## 3. Cleaning steps

`src/preprocessing.py` writes `data/processed/cic_cleaned.csv`. It runs these steps in order:

1. **Exact duplicates removed.** Duplicates are identical across all 80 columns, including `Timestamp`.
2. **Infinite values replaced.** Every ±∞ in a numeric column becomes NaN.
3. **Missing values imputed** with each column's median, computed on the whole cleaned file.
4. **`Timestamp` dropped.**
5. **`BinaryLabel` added.**

No other rows were removed: infinite and missing values were imputed, not dropped.

## 4. Duplicate and invalid-value counts

| Quantity | Count |
|---|---:|
| Raw rows | 1,048,575 |
| Exact duplicate rows removed | **225,628** (21.5%) |
| Rows after cleaning | **822,947** |
| — Benign | 666,273 |
| — SSH-Bruteforce | 117,322 |
| — FTP-BruteForce | 39,352 |
| — Attack total | 156,674 (19.0%) |
| Infinite numeric values (after duplicate removal) | 5,365 |
| Missing numeric values (after duplicate removal) | 2,277 |
| Values imputed with the median (infinite plus missing) | 7,642 |

**Most duplicates were attacks:**
- **FTP-BruteForce:** 79.6% of rows were exact duplicates (193,360 → 39,352).
- **SSH-Bruteforce:** 37.5% (187,589 → 117,322).
- **Benign:** 0.2% (667,626 → 666,273).

**Many duplicates remain without the timestamp.** Duplicate removal used the timestamp, so flows identical in every model feature but recorded at different times were kept. Comparing only the 78 model features, 62,579 of the 156,674 attack rows (39.9%) and 85,560 of the 666,273 Benign rows (12.8%) repeat an earlier row. Source: `results/leakage_analysis/stage3_duplicates.csv`.

## 5. Baseline model

`src/baseline.py` trains the baseline. It uses a fixed seed of 42 throughout.

| Setting | Value |
|---|---|
| Data | Random sample of 100,000 cleaned rows |
| Split | Stratified 80/20: 80,000 training, 20,000 test rows (16,203 Benign, 3,797 Attack) |
| Features | 78 numeric features |
| Model | `StandardScaler` followed by `LogisticRegression(max_iter=1000)` |

## 6. Measured performance

Source: `results/metrics/logistic_regression_baseline.csv` and `results/leakage_analysis/leakage_experiments.csv`.

| Metric | Value |
|---|---:|
| Accuracy | 0.9998 |
| Precision | 0.9989 |
| Recall | 1.0000 |
| F1 | 0.9995 |
| ROC-AUC | 0.9999 |
| False-positive rate | 0.0002 |
| Confusion matrix | TN 16,199, FP 4, FN 0, TP 3,797 |

## 7. Why the near-perfect result raised concerns

A linear model scoring F1 0.9995 suggested that the evaluation was too easy. Possible causes included duplicates, leakage, or features that identify the attack setup. Feven Ghiday investigated this in three stages, with the same 100,000-row sample and split.
- **Original commit:** `d3f1862`, on the `Ghiday` branch. Its files were later imported unchanged into the main line by `a6fa95e`.
- **Code:** `src/leakage_analysis.py` and `src/artifact_analysis.py`.
- **Outputs:** `results/leakage_analysis/`.

**Stage 1: single features almost separate the classes** (`feature_association.csv`, `protocol_by_class.csv`).
- **`Fwd Seg Size Min` alone:** ROC-AUC 0.998.
- **`Dst Port` alone:** ROC-AUC 0.982. The most common attack port, 22, covers 74.9% of attacks but only 0.05% of Benign flows.
- **Protocol:** every attack flow is TCP, against 67.1% of Benign flows.

**Stage 2: removing setup features hardly helps** (`leakage_experiments.csv`). Dropping `Dst Port` and `Protocol`, then also TCP-fingerprint and constant features (63 features left), kept F1 at 0.9843.

**Stage 3: duplicates, splits and feature groups** (`stage3_*.csv`).

*Duplicates:*
- **Exact repeats:** 39.0% of the attack test rows and 7.7% of the Benign test rows appear exactly in the training part, on all 78 features.
- **Near-duplicates:** after scaling, 99.8% of attack test rows and 80.0% of Benign test rows have a training row closer than 0.01. A one-nearest-neighbour rule on the 63 remaining features labels 99.98% of the test rows correctly.

*Checks that did **not** remove the high scores:*
- **Unseen test rows only:** F1 stayed 0.9991 (all features) and 0.9974 (63 features).
- **Imputation medians computed from training rows only:** identical results.
- **Time-based splits:** F1 0.9927 (time-ordered within each label) and 0.9993 (5-minute time blocks).

*Feature groups:*
- **15 core flow features:** F1 0.940.
- **Size and volume features only:** F1 0.723.
- **Timing features only:** F1 0 at threshold 0.5 (no attack predicted), although their ROC-AUC was 0.972.

**What this does and does not show:**
- **Does show:**
  - the subset contained many exact and near-duplicate flows, a common source of over-optimistic evaluation;
  - the two attacks are separable from benign traffic with a few port, protocol and TCP-handshake features.
- **Does not show** that leakage caused the scores. Removing duplicates from the test set, computing medians from training rows only and splitting by time all left the scores near-perfect. The most consistent reading is that this one-day, two-attack subset is an easy classification task. That makes it a poor basis for studying subtle explanation changes, whatever the exact cause.

## 8. Why the project switched to UNSW-NB15

**What the repository records:** the record of the import commit (`a6fa95e`) calls this leakage and artifact analysis "the evidence for switching to UNSW-NB15". The first UNSW-NB15 scripts were committed the same day, September 29, 2026: `27e5c8b`, "New dataset exploration and preprocessing".

**What the later study used from UNSW-NB15:**
- **Separate official training and test partitions.** The test partition was kept locked and used once (P1).
- **Nine attack categories,** used to stratify the attack sample.
- **Documented feature definitions,** used to write and verify the `physical_v1` constraint rules.

**The new dataset was not assumed to be clean.** On UNSW-NB15, the study:
- measured duplicates again (46.6% of an earlier random validation split had an identical training vector);
- built a duplicate-disjoint split;
- reports a large drop on the official test partition.

See the main [README](../../README.md) and the final paper.

## 9. Which files are historical and which can be rerun

| File | Status |
|---|---|
| `src/data_loader.py` | Loads and explores `data/raw/cic.csv` |
| `src/preprocessing.py` | Cleaning (Section 3) |
| `src/baseline.py` | Baseline (Sections 5–6) |
| `src/evaluation.py` | Class-distribution and confusion-matrix figures |
| `src/leakage_analysis.py`, `src/artifact_analysis.py` | Stages 1–3 (Section 7) |
| `results/metrics/logistic_regression_baseline.csv` | Baseline metrics |
| `results/figures/original_class_distribution.png`, `binary_class_distribution.png`, `cleaned_class_distribution.png`, `baseline_confusion_matrix.png` | CIC figures |
| `results/leakage_analysis/*.csv` | Stage 1–3 outputs (10 files) |
| `main.py` | Empty placeholder from the first commit |

The other files in `results/metrics/` and `results/figures/` belong to the early UNSW-NB15 phase.

**Status of these files:**
- **Historical:** all of them. They were produced in September 2026 and were **not** re-executed for the final submission.
- **Can be rerun:** yes, in principle. Two conditions apply:
  - **the same CSV is needed.** The dataset is not redistributed; download CSE-CIC-IDS2018 from the Canadian Institute for Cybersecurity and use the 14 February 2018 file;
  - **results may differ slightly.** The library versions used in September 2026 were not pinned, and the current `requirements.txt` was frozen later for the UNSW-NB15 work.

Run the scripts from the repository root:

```bash
python src/preprocessing.py
python src/baseline.py
python src/evaluation.py
python src/leakage_analysis.py
python src/artifact_analysis.py
```

**Local data files (not in Git):**

| File | Bytes | SHA-256 |
|---|---:|---|
| `data/raw/cic.csv` | 358,223,333 | `acff8bc61376ee031d80878ee6099e0b1a87a1bd711d8068298421418c9f8147` |
| `data/processed/cic_cleaned.csv` | 330,872,100 | `939ad350c8505b0ba4053130a963d9fe2100f1c68f73bafc665b88ccc4c4358c` |
