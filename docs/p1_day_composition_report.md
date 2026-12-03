# P1 capture-day composition: a post-hoc descriptive check

**Status:** post-hoc and descriptive. It was not declared before P1, and it supports no causal interpretation.
Approved on Nov 20, 2026 (Part B). Nothing was fitted, tuned or re-evaluated, and the official test file was not reopened.

- Script: `experiments/unsw_p1_day_composition.py` (sha256 `0207aeef…`), run under `experiments/run_guarded.py`.
- Output: `results/v3_validation/p1_day_composition/day_composition.json` (sha256 `f1c954da…`).

## Inputs

- **P1 row-level outputs** from run `official_20261120_110058`: `feature_vectors.csv.gz` and `predictions.csv.gz`. These stay outside Git; their hashes were checked against the P1 manifest before use.
- **Raw records:** `UNSW-NB15_1..4.csv` (2,540,047 records; hashes as in the P2 report). They were mapped with the same WS1b renames, zero-filling and rate reconstruction as P2.
- **Capture period:** each raw record's period comes from the largest gap in `Stime`, the same split as P2. "Jan22" is the January capture period (before the gap) and "Feb18" the February capture period (after it; its `Stime` values fall on Feb 18 UTC, as in P2). The labels name capture periods, not calendar days in local time.

## Matching

- **Link key:** each of the 82,332 P1 rows was matched on the WS1b link key (19 features plus `dur` rounded to 6 decimals).
- **Day assignment:** a row's day counts as assignable when every raw record it matches lies in one capture period.
- **Reliability gate:** the matched raw records had to agree with the stored P1 vectors on at least 99.9% of the uniquely matched rows, for every one of the 42 features plus label and category.
  - The gate passed.
  - All fields agreed on 100% of rows except `rate`, at 99.990%. `rate` is rebuilt from packet counts and duration.

| Match status | Rows |
|---|---:|
| Unique (one raw record) | 38,936 |
| Multiple raw records | 43,396 |
| Unmatched | 0 |

| Day assignment | Normal | Attack | Total |
|---|---:|---:|---:|
| Jan22 (20,798 unique + 4,119 multiple, same day) | 12,871 | 12,046 | 24,917 |
| Feb18 (18,138 unique + 6,410 multiple, same day) | 15,577 | 8,971 | 24,548 |
| Ambiguous (duplicates in both periods) | 8,552 | 24,315 | 32,867 |

- **Ambiguous rows:** 39.9% of the test rows cannot be placed in a single period. Most of them are Generic attacks (18,162 of 24,315 ambiguous attack rows).
- **Category mix:** it differs by period. For example, Fuzzers: 3,931 in Jan22 and 826 in Feb18; DoS: 895 in Jan22 and 1,862 in Feb18.

## False positives by assigned period (decision threshold 0.5, stored P1 predictions)

FPR = false positives / normal rows in that group.

| Model | Jan22 FPR (FP / 12,871) | Feb18 FPR (FP / 15,577) | Ambiguous FPR (FP / 8,552) | Share of all FPs in Feb18 rows |
|---|---:|---:|---:|---:|
| RF full42 | 0.05% (7) | 52.7% (8,213) | 22.0% (1,881) | 81.3% |
| RF no_ttl39 | 0.38% (49) | 52.8% (8,218) | 22.1% (1,893) | 80.9% |
| XGB full42 | 0.04% (5) | 51.1% (7,954) | 22.9% (1,959) | 80.2% |
| XGB no_ttl39 | 0.30% (38) | 50.6% (7,884) | 22.0% (1,880) | 80.4% |
| MLP full42 | 0.12% (15) | 53.3% (8,299) | 20.3% (1,739) | 82.6% |
| MLP no_ttl39 | 0.39% (50) | 54.2% (8,449) | 20.1% (1,721) | 82.7% |
| LR full42 | 0.08% (10) | 79.1% (12,324) | 23.4% (1,999) | 86.0% |
| LR no_ttl39 | 0.50% (64) | 79.6% (12,404) | 23.4% (2,004) | 85.7% |

The per-model totals equal the P1 false-positive counts; for example, RF full42 has 10,101 FPs out of 37,000 normal rows, an FPR of 27.3%.

## What this shows, and what it does not

**What it shows (descriptive only):**
- In the P1 official test partition, the elevated false-positive rate is concentrated in normal records traceable to the February capture period.
- Normal records traceable only to the January capture period are almost never flagged.
- The pattern holds for all eight pinned models, with and without TTL features.

**What it does not establish:**
- **No causal attribution.** Capture period is confounded with everything else that differs between the periods: services, hosts, traffic mix, and how the partition creators sampled each period.
  - It is not known whether Feb18 normal records are under-represented in the training partition. Checking that would be a further analysis, which was not run.
- **Unique raw-record match is not the same as unique period assignment.** All 82,332 rows matched at least one raw record; 38,936 matched exactly one, while 49,465 rows (unique matches plus multiple matches lying in one period) have a single capture period.
- **Ambiguous rows are excluded.** The 32,867 rows (8,552 normal) that match records in both periods have an intermediate FPR (20–23%). They are not attributed to either period.
- **No link to P2.** This check does not show that P2's within-Feb18 chronological study explains or predicts the P1 false-positive increase.
  - P2 refits models on raw Feb18 data and found FPR of about 2% (9.5% for LR no_ttl39) within that capture. That is a different question, asked with different models.
- **Fixed matching method.** Matching relies on the link key and the WS1b mapping. A different de-duplication rule could assign some multiple-match rows differently.
- **Not predeclared.** Neither a threshold nor any model was adjusted, and the check was not planned before the official-test results were seen.
