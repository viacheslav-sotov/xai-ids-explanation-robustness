# G1 primary: constrained targeted search vs matched random control, results

**Date:** Nov 18, 2026 · **Run:** `results/v3_runs_g1/g1_primary_20261119_013718` · **Spec:** `experiments/step6_g1_spec_v3.json` (approved for the primary scope, commit `0c3eeeb`) · **Analysis:** `experiments/unsw_v3_g1_analysis.py` → `results/v3_runs_g1/analysis_g1_primary_20261119_013718/analysis.json`

**Scope:** full42 Random Forest, XGBoost and MLP; the frozen 27-flow subsample; Budgets A and B; the original G1 method set (canonical, shuffled, multi-start, matched random) at 25/50/100 LIME calls; `physical_v1`; the single-seed objective at LIME seed 11 (attacker knowledge K1).

## 1. Main results

**P1 (primary): no flow reaches a D8 success, so none reaches D14 confirmation, in any of the 72 cells.** The cells are 3 models × 2 budgets × 3 LIME budgets × 4 methods. Not one of the 15,066 checkpoint best candidates even exceeds the held-out band on both measures.

| Unit | Successes | Wilson 95% (primary) | Clopper–Pearson 95%, two-sided (secondary) |
|---|---|---|---|
| Flows, per cell (n = 27) | 0 | [0, 12.5%] | [0, 12.8%] |

- **Budget A was decided before G1 ran.** E0 had already explained every legal Budget-A candidate of these flows, and none met D8. G1 can only select candidates from that lattice, so 0 is a consequence, not a new finding. G1 confirms it: 0 of 7,533 Budget-A checkpoint bests.
- **Budget B is the new information.** Targeted and random search over the larger Budget-B lattice found no D8 success either, for any model, method or LIME budget.
- **Limit of the Budget B finding:** G1 evaluates only each run's best candidates on the held-out seeds. It is a search result, not an exhaustive one. E0 Budget B (pending) would make it exhaustive.

**P2 (frozen six-test family; Holm):**
- **Metric:** held-out Spearman shift of the best candidate at 100 calls, as the per-flow mean of 10 runs per method.
- **Comparison:** shuffled minus random.
- **Ties:** zero differences, defined as |d| ≤ 1e-12, are dropped (D-G1-3).

| Member | Flows nonzero / ties | Shuffled better / random better | Mean shift shuffled / random | Rank-biserial r | p (unadjusted) | p (Holm) |
|---|---|---|---|---|---|---|
| RF, A | 10 / 17 | 0 / 10 | 0.0060 / 0.0070 | −1.00 | 0.0020 | **0.012** |
| RF, B | 17 / 10 | 4 / 13 | 0.0116 / 0.0121 | −0.62 | 0.023 | 0.070 |
| XGBoost, A | 9 / 18 | 0 / 9 | 0.0080 / 0.0085 | −1.00 | 0.0039 | **0.020** |
| XGBoost, B | 12 / 15 | 3 / 9 | 0.0153 / 0.0160 | −0.59 | 0.077 | 0.154 |
| MLP, A | 1 / 26 | 0 / 1 | 0.0119 / 0.0119 | — | not tested (< 2 nonzero pairs) | 1 |
| MLP, B | 8 / 19 | 1 / 7 | 0.0211 / 0.0247 | −0.94 | 0.016 | 0.062 |

The median difference is 0 in all six members, because most flows tie.

**Reading P2:**
- **Direction and significance:** where flows differ, the **random control** reaches a slightly larger held-out shift than the shuffled greedy search. After Holm correction this is significant only for RF and XGBoost in Budget A.
- **Effect size:** the absolute effects are tiny, with mean shifts below 0.025 on a 0–2 scale.
- **Why random does better:** the two methods have equal caps, but random spends more (Section 3). Within the same 100-call cap, the random control evaluates the **whole** Budget-A lattice in most runs, while greedy search stops at a local optimum after about 14 calls. Random therefore finds the lattice's best seed-11 candidate more often.
- **What P2 does not show:** P2 does not show a weaker optimiser at equal spending.

## 2. Exploratory: calls-matched comparison (D-G1-4, not part of P2)

**Method:**
- **Pairing:** each random run is cut at the number of calls its paired shuffled run, with the same seed index, actually spent.
- **Metric:** the search-seed objective. Comparing held-out shifts would need explanations of the truncated candidates, which were not computed.

| Model, budget | Calls spent: shuffled / random at cap | Mean objective: shuffled / random at the same calls / random at cap | Flows: shuffled better / random better / tied |
|---|---|---|---|
| RF, A | 14.1 / 27.9 | 0.00075 / 0.00083 / 0.00084 | 2 / 7 / 18 |
| RF, B | 35.8 / 75.4 | 0.00145 / 0.00150 / 0.00153 | 7 / 8 / 12 |
| XGBoost, A | 13.7 / 27.9 | 0.0451 / 0.0484 / 0.0489 | 3 / 4 / 20 |
| XGBoost, B | 33.1 / 75.3 | 0.0631 / 0.0652 / 0.0654 | 3 / 7 / 17 |
| MLP, A | 14.0 / 27.9 | 0.0110 / 0.0110 / 0.0110 | 3 / 0 / 24 |
| MLP, B | 32.3 / 75.4 | 0.0168 / 0.0171 / 0.0173 | 2 / 5 / 20 |

At matched spending, most flows tie, and the remaining differences are small and mixed in direction. This is descriptive and exploratory, so no test is applied.

## 3. Search behaviour and query use (descriptive)

Values are means per run; the cap is 100 calls, or 25/50/100 for multi-start.

| Model, budget | Method | Calls spent (max) | Lattice coverage | Stopped before cap | Best is the original | Benign rejections |
|---|---|---|---|---|---|---|
| RF, A | canonical / shuffled / multi-start / random | 15 / 14 / 17 / 28 (max 100) | 66% / 62% / 76% / 100% | 27/27, 270/270, 799/810, 250/270 | 5, 50, 150, 40 | 0 |
| RF, B | canonical / shuffled / multi-start / random | 41 / 36 / 38 / 75 | 49% / 45% / 49% / 88% | 26/27, 268/270, 439/810, 200/270 | 1, 10, 41, 0 | 0 |
| XGBoost, A | canonical / shuffled / multi-start / random | 14 / 14 / 16 / 28 | 65% / 62% / 72% / 100% | 27/27, 270/270, 808/810, 250/270 | 9, 90, 270, 90 | 2, 9, 45, 20 |
| XGBoost, B | canonical / shuffled / multi-start / random | 35 / 33 / 36 / 75 | 46% / 44% / 48% / 88% | 27/27, 270/270, 453/810, 200/270 | 4, 40, 127, 40 | 2, 9, 48, 30 |
| MLP, A | canonical / shuffled / multi-start / random | 15 / 14 / 15 / 28 | 69% / 63% / 69% / 100% | 27/27, 270/270, 810/810, 250/270 | 11, 110, 330, 110 | 0 |
| MLP, B | canonical / shuffled / multi-start / random | 34 / 32 / 35 / 75 | 46% / 43% / 46% / 88% | 27/27, 270/270, 476/810, 200/270 | 4, 40, 129, 40 | 0 |

**Stopping:**
- **Greedy methods** stop at a local optimum in almost every run.
- **Multi-start:** its 25-, 50- and 100-call runs are separate tasks. Runs hit their cap in 334–371 of 810 Budget-B runs and in at most 11 of 810 Budget-A runs.
- **The random control:** it stops at the 2,000-attempt limit in 250 of 270 runs in A and 200 of 270 in B. In Budget A this coincides with full lattice coverage (100%). The remaining runs, in the larger Budget-B lattices, stop at the 100-call cap.

**Prediction preservation:**
- Candidates that the model would classify as benign are rejected before any explanation. This happened only for XGBoost (A: 76, B: 89 rejections in total).
- Every best candidate is still classified as an attack.

**Objective scores (seed 11):**

| Model | Mean best, A | Mean best, B | Maximum |
|---|---|---|---|
| RF | 0.0008 | 0.0015 | 0.0065 |
| XGBoost | 0.045–0.049 | 0.061–0.065 | 0.143 |
| MLP | 0.011 | 0.016–0.017 | 0.142 |

Seed-11 explanations do move under Budget-A edits, but only slightly.

**Held-out changes of the best candidates:**
- The median top-10 shift is 0 everywhere except XGBoost B (0.045).
- The median Spearman shift is 0.004–0.018, and the maximum is 0.087 (MLP).
- No best candidate exceeds the top-10 band or the Spearman band, even separately.

**Physical status of the best candidates:**
- Roughly half of the non-original bests are `unverified_dependencies` (for example RF B multi-start: 429 unverified vs 340 consistent).
- These could not have counted as successes even with a large shift. With 0 band exceedances, this does not change any count.

**Query accounting:**
- Every cached and fresh call was charged identically (audit A3).
- No run exceeded its cap (A1).
- 9,042 explanations were computed fresh, 11,300 were reused from E0, and Budget A needed 0 fresh calls (A7).

## 4. Integrity and reproducibility

| Check | Result |
|---|---|
| Tasks | 8,262 planned, 8,262 written, each with exactly its planned spec; no extra files; 0 failed |
| Checkpoints | 15,066 (5,022 per model = 54 canonical × 3 + 540 shuffled × 3 + 1,620 multi-start × 1 + 540 random × 3) |
| Cache | 20,342 lines = 11,300 imported + 9,042 new; 0 unparseable; 0 duplicate keys; SHA-256 `9a38076c…` |
| Run identity | spec, protocol, the 8 code files and the 3 model hashes recorded at launch equal the current files (the run can be resumed under the same identity) |
| Audit A1–A8 (`results/v3_runs_g1/g1_primary_audit.json`) | 0 problems; objective recomputed in the held-out phase for all 15,066 bests, gap 0.0 |
| E0 import | 11,300 entries from the pinned E0 cache `7f2140ac…`; E0 records unchanged |
| Official test partition | never opened; guard active throughout; `official_test_used: false` |
| Runtime | 8,438 s (2.3 h), single process, BelowNormal priority; AC settings restored automatically at 21:58 (verified) |
| Regression | 403 of 403 tests pass after the run; 4 of 4 v1 replays identical |

**One analysis detail fixed before any result:**
- **Rule:** |difference| ≤ 1e-12 counts as a tie in the Wilcoxon test and the calls-matched counts.
- **Why:** the smoke data showed identical per-flow means differing by 1e-16 through floating-point summation order.
- **Timing:** the rule was set while the primary run was still in its first minutes, before any primary output was read.

## 5. What this result is, and is not

- **What it is:** the K1 attacker (it knows the model, the LIME configuration and the seed) runs a greedy or random search over `physical_v1` edits within Budgets A and B with up to 100 LIME queries. For these three full42 models and 27 flows, it produced **no explanation change beyond normal LIME seed variation**.
- **What it is not:**
  - not evidence of general robustness;
  - not a statement about larger budgets, other edit spaces, the multi-seed attacker (G2), unconstrained edits (G4), TreeSHAP-targeted search or other models.
- **Physical validity:** candidates are only consistent with the checked rules or have unverified timing dependencies. **None is claimed to be physically realizable at the packet level.**
- **P2 confounds the search strategy with how many queries are spent** (equal caps, unequal spend). Read the calls-matched comparison alongside it.
- **The sample:** 27 flows conditionally selected (detected by all primary models), stratified by category and flow type. Wilson and Clopper–Pearson intervals of [0, 12.5–12.8%] per cell are wide.

## 6. Files

- **Run folder** (`results/v3_runs_g1/g1_primary_20261119_013718/`, 334 MB, 16,533 files): kept local and not committed because of its size. The SHA-256 of every file is in `results/v3_runs_g1/g1_primary_file_manifest.json`.
- **Committed:**
  - `analysis_g1_primary_20261119_013718/analysis.json`: all numbers in this report;
  - `g1_primary_audit.json`;
  - the manifest;
  - this report;
  - the analysis script.
- **Reproduce:** `python experiments/unsw_v3_g1_analysis.py results/v3_runs_g1/g1_primary_20261119_013718`.

## 7. Regression checks after the run

- **Full fast suite:** 403 passed, 0 failed (after the run).
- **v1 replays:** 4 of 4 identical.
