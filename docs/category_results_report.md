# Category-level results (E0, G1, G4)

**Date:** Nov 19, 2026

**Script:** `experiments/unsw_v3_category_tables.py`, run under `experiments/run_guarded.py`.

**Output:** `results/v3_prep/category_tables/` (`e0_by_category.csv`, `g1_by_category.csv`, `g4_by_category.csv`, `run_record.json`).

**Inputs:** the verified E0 Budget A run, the G1 primary run, and the G4 primary and secondary runs.
- They are read only: all 33 input files have identical SHA-256 before and after the run.
- **Nothing was recomputed.**

**Consistency with the published totals.** Summed over categories, the tables reproduce the report totals:
- E0 detected flows and candidates per variant (Table 3 of the manuscript);
- G4 primary Random Forest: 17 D8 flows, 12 D14 flows, 304 D8 and 132 D14 candidates;
- G4 secondary MLP: 6 D8 flows, 16 D8 candidates, 0 D14.

## How to read these tables

- **E0** uses the frozen 263-flow sample: 30 flows per category, but Worms has only 23 because the eligible pool was too small. These are the only category rows with usable intervals.
  - Every category has 0 D8, 0 D14 and, for the tree models, 0 D11 flows.
  - The table therefore shows Wilson 95% upper bounds: about 11.3% for 30 detected flows and 14.3% for Worms.
- **G1 and G4** use the frozen 27-flow subsample, with **3 flows per category**.
  - Their category rows are **descriptive counts, not population estimates**.
  - A Wilson interval for 3 flows spans most of [0, 1] (for 1/3: 6.1–79.2%), so no category comparison can be made from them.
- **Undetected flows** are excluded from the denominators, as in the reports.

**E0 table 1. Detected flows / sampled flows, and the Wilson 95% upper bound on the per-category D14 rate (0 successes everywhere):**

| Category | RF 42 | RF 39 | XGB 42 | XGB 39 | MLP 42 | MLP 39 | LR 42 | LR 39 |
|---|---|---|---|---|---|---|---|---|
| Analysis | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 28/30 (≤12.1%) | 29/30 (≤11.7%) |
| Backdoor | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 27/30 (≤12.5%) | 30/30 (≤11.3%) |
| DoS | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) |
| Exploits | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) |
| Fuzzers | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 29/30 (≤11.7%) |
| Generic | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) |
| Reconnaissance | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) |
| Shellcode | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 30/30 (≤11.3%) | 29/30 (≤11.7%) | 30/30 (≤11.3%) |
| Worms | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) | 23/23 (≤14.3%) |

**E0 table 2. Closest approach to the D8 thresholds (smallest per-flow margin in the category; > 0 means inside the band):**

| Category | RF 42 | RF 39 | XGB 42 | XGB 39 | MLP 42 | MLP 39 | LR 42 | LR 39 |
|---|---|---|---|---|---|---|---|---|
| Analysis | 0.136 | 0.176 | 0.340 | 0.416 | 0.136 | 0.091 | 0.270 | 0.282 |
| Backdoor | 0.136 | 0.127 | 0.371 | 0.318 | 0.108 | 0.125 | 0.259 | 0.268 |
| DoS | 0.121 | 0.153 | 0.335 | 0.221 | 0.155 | 0.024 | 0.258 | 0.211 |
| Exploits | 0.138 | 0.102 | 0.327 | 0.288 | 0.182 | 0.063 | 0.288 | 0.194 |
| Fuzzers | 0.136 | 0.147 | 0.330 | 0.348 | 0.132 | 0.060 | 0.255 | 0.221 |
| Generic | 0.127 | 0.111 | 0.353 | 0.247 | 0.136 | 0.062 | 0.220 | 0.200 |
| Reconnaissance | 0.136 | 0.169 | 0.371 | 0.311 | 0.122 | 0.107 | 0.284 | 0.209 |
| Shellcode | 0.136 | 0.163 | 0.371 | 0.371 | 0.107 | 0.116 | 0.258 | 0.218 |
| Worms | 0.136 | 0.173 | 0.419 | 0.195 | 0.152 | 0.122 | 0.285 | 0.244 |

**G1 (constrained search, 3 flows per category; all D8 and D14 counts are 0). Closest top-10 margin per category:**

| Category | RF 42 A | RF 42 B | XGB 42 A | XGB 42 B | MLP 42 A | MLP 42 B |
|---|---|---|---|---|---|---|
| Analysis | 0.182 | 0.182 | 0.462 | 0.325 | 0.182 | 0.182 |
| Backdoor | 0.136 | 0.091 | 0.416 | 0.280 | 0.114 | 0.114 |
| DoS | 0.182 | 0.182 | 0.462 | 0.371 | 0.182 | 0.136 |
| Exploits | 0.182 | 0.182 | 0.280 | 0.280 | 0.182 | 0.182 |
| Fuzzers | 0.182 | 0.182 | 0.352 | 0.352 | 0.182 | 0.182 |
| Generic | 0.182 | 0.182 | 0.249 | 0.249 | 0.182 | 0.182 |
| Reconnaissance | 0.136 | 0.136 | 0.371 | 0.371 | 0.333 | 0.333 |
| Shellcode | 0.136 | 0.136 | 0.280 | 0.280 | 0.000 | 0.000 |
| Worms | 0.136 | 0.136 | 0.416 | 0.280 | 0.333 | 0.333 |

**G4 (unconstrained diagnostic, 3 flows per category): flows with D8 / flows with D14 (candidates D8 / D14):**

| Category | RF 42 | XGB 42 | MLP 42 | RF 39 | XGB 39 | MLP 39 |
|---|---|---|---|---|---|---|
| Analysis | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/0 (5/0) |
| Backdoor | 2/1 (30/2) | 0/0 | 0/0 | 0/0 | 0/0 | 1/0 (5/0) |
| DoS | 1/1 (27/25) | 0/0 | 0/0 | 0/0 | 0/0 | 1/0 (2/0) |
| Exploits | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/0 (4/0) |
| Fuzzers | 3/1 (27/1) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Generic | 2/1 (34/25) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Reconnaissance | 3/2 (68/33) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Shellcode | 3/3 (50/14) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Worms | 3/3 (68/32) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

**TreeSHAP D11** met its criterion for no candidate in any G4 condition (RF and XGBoost; primary and secondary), so every category has 0 D11 flows.

## Observations (descriptive)

- **E0:** no category approaches the thresholds closely, except the MLP no_ttl39 explanations of a few DoS, Fuzzers, Generic and Exploits flows (smallest margins 0.02–0.06). XGBoost's wide seed noise keeps all its categories far from the thresholds (margins ≥ 0.19).
- **G4 primary (Random Forest):** D8 or D14 flows occur in seven of the nine categories, but not in Analysis or Exploits. All three Shellcode and all three Worms flows are confirmed.
  - Every RF success involves the `sttl` 254 → 255 edit (see `docs/g4_primary_report.md`). The category pattern therefore most likely reflects which sampled flows have `sttl` = 254, not a property of the attack category.
  - With 3 flows per category, these counts cannot rank categories.
- **G4 secondary (MLP no_ttl39):** the six unconfirmed D8 flows fall in Analysis, Backdoor, DoS and Exploits. None is confirmed.

## Limitations

- **Category comparisons:** the G1 and G4 category rows (n = 3) do not support category-level conclusions. Only E0 gives category-level bounds, and those are bounds on a null result under the constrained Budget-A policy.
- **Sample:** the frozen sample is conditionally selected (attacks detected by every full42 model) and is stratified by category, not proportional to category frequency.
