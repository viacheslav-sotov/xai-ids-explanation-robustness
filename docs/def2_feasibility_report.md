# DEF-2 preparation: CP-2 feasibility counts and timing benchmark

**Date:** Nov 19, 2026

**Script:** `experiments/unsw_v3_def2_feasibility.py`, run under `experiments/run_guarded.py`.

**Output:** `results/v3_prep/def2_feasibility/` (`feasibility_counts.json`, `timing_benchmark.json`).

**Design:** `docs/defense_calibration_cp2_cp3_rev.md` (CP-2 approved; CP-3 still pending final approval).

**This is preparation only:**
- no flow was drawn into C_fit, C_cal or V;
- no screening score was computed;
- the benchmark's explanations were discarded;
- the official test partition was not opened.

## 1. Feasibility counts (CP-2)

**Population:** clean flows on the validation side of the duplicate-disjoint split (34,881 rows: 23,760 attack, 11,121 normal; split digest `1d4c347d…`) that the pinned full42 model flags as Attack (P(Attack) ≥ 0.5).

**Exclusion set X:**
- the frozen 263-flow sample;
- the 10 v2 pilot flows, which include transfer flow 74771;
- every flow sharing a 42-feature vector with them: 273 groups, 285 validation rows.

**Deduplication:** one flow per identical feature vector.

| | RF full42 | XGBoost full42 | MLP full42 |
|---|---|---|---|
| Alerts (rows) | 24,177 | 24,080 | 24,121 |
| A: attack alerts (rows) / after X | 23,232 / 22,947 | 23,222 / 22,937 | 23,049 / 22,765 |
| A: distinct vectors (pool) | **9,075** | **9,053** | **8,900** |
| A: rows in duplicate groups (groups; largest) | 15,375 (1,503; 415) | 15,396 (1,512; 415) | 15,365 (1,500; 415) |
| A: TCP / other (pool) | 7,011 / 2,064 | 6,980 / 2,073 | 6,866 / 2,034 |
| N: false-positive normal alerts (rows) | 945 | 858 | 1,072 |
| N: distinct vectors (pool) | **876** | **793** | **979** |
| N: rows in duplicate groups (groups; largest) | 125 (56; 5) | 123 (58; 5) | 170 (77; 5) |
| N: TCP / other (pool) | 723 / 153 | 649 / 144 | 805 / 174 |
| Normal share of alerts (rows) [Wilson 95%] | 3.91% [3.67, 4.16] | 3.56% [3.34, 3.81] | 4.44% [4.19, 4.71] |
| Tier per stratum (A / N) | full / full | full / full | full / full |
| C_fit / C_cal / V per stratum | 100 / 199 / 200 | 100 / 199 / 200 | 100 / 199 / 200 |

**Category composition of the A pools** (distinct vectors):

| Model | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Reconnaissance | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|
| RF | 42 | 74 | 578 | 3,692 | 2,510 | 755 | 1,236 | 187 | 1 |
| XGBoost | 48 | 74 | 574 | 3,684 | 2,495 | 755 | 1,236 | 186 | 1 |
| MLP | 51 | 72 | 567 | 3,688 | 2,347 | 754 | 1,233 | 187 | 1 |

**Identity checks:**
- **Training side:** 0 pool vectors are shared with the training side, for every model and stratum.
- **No label conflict:** 0 feature vectors occur in both an A and an N alert. Label-conflict groups are excluded by the split.
- **Shared alerts:** the three models' pools overlap heavily. For A, 8,706–8,931 shared vectors per pair; for N, 622–687.

**Implications for the draw:**
- **Sizes:** all three models reach the full tier in both strata, so no size has to be reduced.
- **Category allocation:** proportional allocation of 499 A flows would give Worms 0 and Analysis 2–3 flows. Worms has only one eligible vector, so the A part cannot be category-balanced. The shortfall is recorded, and the A results describe the validation-side alert mix, not every category.
- **Deployment prevalence:** normal flows are about 4% of alerts. A 50/50 calibration design over-represents false-positive normals 11- to 14-fold relative to this validation mix. That is why CP-3 calibrates and reports each stratum separately rather than pooling.
- **Deduplication:** in A, 67–68% of alert rows belong to groups of identical vectors, up to 415 copies of one vector. Deduplication gives each distinct flow equal weight. A rate weighted by the original row frequency would differ, and would be reported only as a separate, labelled row.
- **Still to be checked at draw time** (audit A-4): that no modified E0, G1 or G4 candidate vector appears in C or V. This needs the candidate files and is part of the draw step, not of these counts.

## 2. Timing benchmark (DD-10)

**Set-up:**
- **Flows:** 30 flows of the frozen attack sample (the lowest 30 official ids), not from the calibration pool.
- **Calls:** 5 LIME calls per flow (seeds 501–504 and 301; 5,000 samples), plus 1 TreeSHAP call for the tree models.
- **Run:** single process, normal priority, laptop otherwise idle; total 100 s.

| Model | LIME call mean (median; p95) | Mean explanation, 5 calls | TreeSHAP call | One DEF-2 screening (4 LIME + 1 TreeSHAP) |
|---|---|---|---|---|
| RF full42 | 0.233 s (0.230; 0.258) | 1.17 s | 0.400 s (explainer build 1.07 s) | **1.33 s** |
| XGBoost full42 | 0.129 s (0.127; 0.137) | 0.64 s | 0.026 s (build 0.22 s) | **0.54 s** |
| MLP full42 | 0.067 s (0.067; 0.070) | 0.34 s | — | **0.27 s** (4 LIME) |

**Peak memory:** 998 MB (working set).

## 3. Predicted cost of the non-adaptive DEF-2 evaluation

**Assumption:** the timings above, with 998 screened clean alerts per model (100 + 199 + 200 per stratum, two strata).

| Item | Screenings | Predicted time |
|---|---|---|
| RF calibration + evaluation | 998 | about 22 min |
| XGBoost calibration + evaluation | 998 | about 9 min |
| MLP calibration + evaluation | 998 | about 4.5 min |
| G4 primary RF D8 candidates (304) plus their 27 original flows | 331 | about 7.5 min |
| G1 near misses (closest 20 per model) | 60 | about 1 min |
| **Total** | | **about 45 min** of explainer time; about 1–1.5 h at BelowNormal priority with I/O |

**Not included:**
- the threshold-aware adaptive attacker (DD-8). It needs a new search and is not part of this prediction.
- the MLP no_ttl39 D8 candidates from G4 secondary. Screening them would need a separate calibration of the MLP no_ttl39 model, adding about 5 min.

## 4. Decisions still open before DEF-2 can run

| ID | Decision | Status |
|---|---|---|
| CP-3a (final) | PAC rule, α = 0.05, δ_A = δ_N = 0.025, with the simultaneous guarantee as stated | pending |
| CP-3c | Score transform T (uncapped tail term) and the handling of constant scores and infeasible strata | pending |
| CP-2b (final) | Size tiers: the counts show the full tier is reachable for all three models in both strata | pending (no reduction needed) |
| — | Category allocation of the A part, given that Worms has 1 eligible vector | pending: record as a shortfall, as proposed |
| — | Approval to run the non-adaptive DEF-2 evaluation (calibrate, freeze, then score V and the candidates) | not yet requested |
| — | Whether to include the MLP no_ttl39 condition | open |
