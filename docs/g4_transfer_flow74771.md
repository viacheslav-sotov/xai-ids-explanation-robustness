# G4 historical-candidate transfer check (D-G4-7)

**Date:** Nov 19, 2026 · **Script:** `experiments/unsw_v3_g4_transfer.py` · **Result:** `results/v3_runs_g4/transfer_flow74771/transfer.json`

**Status of this check:** outcome-selected and descriptive. It is separate from the G4 v3 primary experiment (`docs/g4_primary_report.md`), is never pooled with it and is never counted. It was run only after the primary result was saved, audited and committed (`3356730`).

## Setup

- **Candidates:** the three confirmed successes of the original G4 pilot (XGBoost v2) and the three non-success controls used by PC-2.
- **Flow:** official id 74771 (v2 validation position 15741).
  - It is not in the v3 27-flow sample and is not on the v3 training side.
  - Its v3 feature row is identical to the v2 row.
  - It has `sttl = 254`, `dttl = 252`, and the v3 XGBoost attack probability is 0.816.
- **How the candidates were applied:** the saved feature changes were applied to the v3 row. Every candidate is legal under `unconstrained_g4_v1` and still an attack under v3 XGBoost (p = 0.84–0.99).
- **Scoring:** the pinned v3 XGBoost full42 model, v3 LIME, and the unchanged D8 code (held-out 22/33/44/55) and D14 code (401–404). 63 explanations were computed, in the check's own cache.

## Result

| Candidate (historical role) | v2 held-out top-10 Jaccard (band 0.538) | v3 held-out top-10 Jaccard | v3 held-out Spearman | v3 D8 / D14 |
|---|---|---|---|---|
| success 1 | 0.516 | 0.543 | 0.582 | no / no |
| success 2 | 0.492 | 0.511 | 0.594 | no / no |
| success 3 | 0.516 | 0.543 | 0.581 | no / no |
| control 1–3 | 0.575–0.613 | 0.603 | 0.659–0.685 | no / no |

The v3 bands for this flow are top-10 Jaccard 0.538 and Spearman 0.541; the confirmation bands are 0.538 and 0.552.

**Outcome:** **0 of 3 historical successes transfer** to the v3 XGBoost model, and 0 of 3 controls are flagged.

**How close the successes come:**
- **Successes 1 and 3:** they now sit just above the top-10 band (0.543 against 0.538).
- **Success 2:** it is still below the top-10 band, but its Spearman shift (0.594 against 0.541) no longer exceeds the Spearman band.
- **Overall:** under v3 the explanation moves about as much as it did under v2, but not quite past both thresholds.

**Observation linking this check to the primary result:** all six historical candidates, both the successes and the controls, set `sttl` from 254 to 255. This is the same edit that produces every Random Forest success in the v3 primary run. This suggests that the historical v2 XGBoost successes involved the same rare-bin effect hypothesized in `docs/g4_primary_report.md`, Section 2. Like that explanation, this is a supported hypothesis, not a proven cause.

**Read-only inputs:** the pilot run files and the PC-2 result are unchanged (hashes checked before and after). The official test partition was not used.

**Physical status:** every candidate violates a checked rule or has unverified dependencies. None is claimed to be physically realizable.
