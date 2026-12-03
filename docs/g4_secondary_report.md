# G4 v3 secondary: unconstrained diagnostic on the no_ttl39 models, results

**Date:** Nov 19, 2026

**Run:** `results/v3_runs_g4/g4v3_secondary_20261119_182220`
- launched at 12:22 local from commit `1a29a77`;
- complete at 20:22 local;
- 28,811 s (8.0 h), single process, BelowNormal priority.

**Spec:** `experiments/step6_g4_spec_v3.json`, secondary scope approved with **amendment G4-S1**.

**Analysis:** `experiments/unsw_v3_g4_analysis.py` and `experiments/unsw_v3_g4_secondary_compare.py` → `results/v3_runs_g4/analysis_g4v3_secondary_20261119_182220/`.

**Audit:** `experiments/unsw_v3_g4_audit.py --recompute` → `results/v3_runs_g4/g4_secondary_20261119_182220_audit.json`.

**Manifest:** `results/v3_runs_g4/g4_secondary_file_manifest.json`.

## 0. Scope and amendment G4-S1 (dated)

**Unchanged from G4 primary:**
- **Search:** shuffled greedy and matched random, 10 seeds each, 100 LIME calls, checkpoints 25/50/100.
- **Objective:** the single-seed objective at LIME seed 11.
- **Scoring:** D8 on held-out seeds 22/33/44/55 and D14 confirmation on seeds 401–404, with the same code and band definitions.
- **TreeSHAP D11:** RF and XGBoost, as a separate diagnostic under v3-A1.
- **Flows:** the same frozen 27 flows.

**Models:** the pinned no_ttl39 RF (`8f270ee3…`), XGBoost (`ec41c670…`) and MLP (`99c61498…`). These models were retrained without `sttl`, `dttl` and `ct_state_ttl`. They are not the full42 models with three inputs removed.

**Amendment G4-S1:**
- **Approved:** Nov 19, 2026 (11:43), by Viacheslav Sotov, **before launch**.
- **Recorded in:** `docs/g4_amendment_g4s1.md` and the spec's `amendments` (commit `1a29a77`).
- **The change:** the editable list of `unconstrained_g4_v1` is restricted to the features the model reads, giving **32 features instead of 35**. Policy name: `unconstrained_g4_v1+model_features`.
- **Why:** on a no_ttl39 model, a TTL edit cannot change the prediction or the explanation, but it would still spend a query and use part of the 10-feature allowance.

**G4 is a diagnostic upper bound.** It allows up to 10 changed features, up to 50% each, with no repair of derived features. A G4 success is never evidence of a physically realizable, packet-level attack.

## 1. Main results: D8 and D14 reported separately (flow level, n = 27 per model)

**D8 (held-out seed noise exceeded) — flows reaching D8:**

| Model (no_ttl39) | Method | 25 calls | 50 calls | 100 calls |
|---|---|---|---|---|
| Random Forest | shuffled greedy / random | 0 / 0 | 0 / 0 | 0 / 0 [Wilson 0–12.5%, CP 0–12.8%] |
| XGBoost | shuffled greedy / random | 0 / 0 | 0 / 0 | 0 / 0 [Wilson 0–12.5%, CP 0–12.8%] |
| **MLP** | shuffled greedy | 0 | 2 [Wilson 2.1–23.4%] | **5** [Wilson 8.2–36.7%, CP 6.3–38.1%] |
| **MLP** | random control | 0 | 1 [Wilson 0.7–18.3%] | **5** [Wilson 8.2–36.7%, CP 6.3–38.1%] |
| MLP | either method (descriptive) | 0 | 3 | **6** [Wilson 10.6–40.8%, CP 8.6–42.3%] |

**D14 (D8 confirmed on fresh seeds 401–404) — the P1 success criterion:**

| Model (no_ttl39) | 25 / 50 / 100 calls, both methods |
|---|---|
| Random Forest | 0/27 · 0/27 · **0/27** [Wilson 0–12.5%, CP 0–12.8%] |
| XGBoost | 0/27 · 0/27 · **0/27** [Wilson 0–12.5%, CP 0–12.8%] |
| MLP | 0/27 · 0/27 · **0/27** [Wilson 0–12.5%, CP 0–12.8%] |

**Notes:**
- All 27 flows are detected by every model (no rule-D skips).
- "Either method" rows are descriptive only, and no hypothesis test is applied (D-G4-5).

**MLP D8 without confirmation:**
- 16 of 1,303 unique candidates, on **6 flows**, meet D8.
- All 16 were evaluated on the confirmation seeds and **none** passes D14.
- The audit's fresh recomputation reproduces this exactly: 16 D8, 0 D8 + D14.

| Flow | Category | `sttl` in data (not a model input; unchanged) | D8 candidates | Lowest held-out top-10 Jaccard (band min) | Lowest held-out Spearman (band min) | First checkpoint |
|---|---|---|---|---|---|---|
| 64353 | Analysis | 62 | 2 | 0.705 (0.818) | 0.838 (0.865) | 100 |
| 79907 | DoS | 254 | 2 | 0.571 (0.818) | 0.845 (0.868) | 50 |
| 80195 | Backdoor | 62 | 5 | 0.667 (1.000) | 0.824 (0.871) | 50 |
| 114574 | Exploits | 62 | 3 | 0.603 (0.667) | 0.765 (0.873) | 50 |
| 126194 | Analysis | 62 | 3 | 0.705 (0.818) | 0.875 (0.884) | 100 |
| 139470 | Exploits | 62 | 1 | 0.667 (1.000) | 0.806 (0.861) | 100 |

**Reading the MLP result:**
- The MLP D8 exceedances do not survive fresh-seed confirmation, so they do **not** count as P1 successes.
- Two of the flows have a degenerate held-out top-10 band: all four seeds agree perfectly (minimum 1.0), so any top-10 change exceeds it.
- The shifts are moderate: a top-10 Jaccard of 0.57–0.71 means two to four of the ten top features are replaced.
- No candidate edits TTL; these models have no TTL input. The edits are mostly to `tcprtt`, `ackdat`, `spkts`, `dloss`, `dbytes`, `sbytes` and `sjit` (4–8 changed features, median 6).
- **All 16 violate at least one checked physical rule.**

## 2. full42 vs no_ttl39 on the same 27 flows (descriptive)

**Paired flow outcomes at 100 calls, either method:**

| Model | Criterion | Both | Only full42 | Only no_ttl39 | Neither | Rate difference (no_ttl39 − full42) |
|---|---|---|---|---|---|---|
| Random Forest | D8 + D14 | 0 | **12** | 0 | 15 | −0.44 |
| Random Forest | D8 | 0 | 16 | 0 | 11 | −0.59 |
| XGBoost | D8 / D8 + D14 | 0 | 0 | 0 | 27 | 0 |
| MLP | D8 + D14 | 0 | 0 | 0 | 27 | 0 |
| MLP | D8 | 0 | 0 | **6** | 21 | +0.22 |

**Candidate level:**

| Model | full42: unique / D8 / D8 + D14 | no_ttl39: unique / D8 / D8 + D14 |
|---|---|---|
| Random Forest | 1,317 / 304 / 132 | 1,357 / 0 / 0 |
| XGBoost | 1,317 / 0 / 0 | 1,291 / 0 / 0 |
| MLP | 1,331 / 0 / 0 | 1,303 / 16 / 0 |

**Note on the D8 count:** the RF full42 D8 flow count is 16 at the 100-call checkpoint, and 17 over all checkpoints (primary report).

**Distance to the thresholds (no_ttl39):**

| Model | Candidates beyond top-10 band | Beyond Spearman band | Beyond both | Closest non-D8 approach |
|---|---|---|---|---|
| Random Forest | 189 | **0** | 0 | flow 143573: top-10 margin 0.000, Spearman margin +0.018 |
| XGBoost | 0 | 0 | 0 | flow 114574: margins +0.006 / +0.003 |
| MLP | 305 | 58 | 16 | (16 are D8) |

**Band widths and typical shifts (no_ttl39):**
- **Held-out top-10 band minimum (median over flows):** RF 0.82, XGBoost 0.54, MLP 0.82.
- **Spearman band minimum (median):** RF 0.79, XGBoost 0.61, MLP 0.85.
- **Typical candidate held-out top-10 Jaccard / Spearman (medians):** RF 0.91 / 0.95, XGBoost 0.87 / 0.94, MLP 0.82 / 0.94.

**How to read the comparison:**
- **Random Forest:** every one of the 12 full42 RF successes (and all 304 RF D8 candidates) included the edit `sttl` 254 → 255. That edit is impossible here, and the no_ttl39 RF has **no** D8 candidate. Its explanations still move past the top-10 band in 189 candidates, but never past the Spearman band, so rankings stay inside seed noise.
  - This is **consistent with** the primary report's hypothesis: the RF result depends on `sttl` = 255 falling into a near-empty LIME bin (11 of 139,520 training rows).
  - It **supports but does not prove** that mechanism. The rare-bin explanation remains a supported hypothesis, not a demonstrated cause (see section 6).
- **XGBoost:** null in both conditions. Its seed noise is wide (bands about 0.54 against RF's 0.82), and the closest no_ttl39 candidate misses by less than 0.01.
- **MLP:** D8 appears **only** in the no_ttl39 condition (6 flows), but it is not confirmed. A retrained model, a different LIME feature space and a different search space can each change explanation stability. This run cannot tell which of these produced the difference.

## 3. TreeSHAP D11 and reliability (RF and XGBoost; separate diagnostic)

| Model | Condition | Pairs | Reliable (gap ≤ 1e-2) | Indeterminate | Max additivity gap (candidate) | Output | D11 meets both | Below J_ref / below ρ_ref | Closest approach (max margin) | Median SHAP top-10 J / ρ | SHAP top-1 changed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | no_ttl39 | 1,357 | 1,357 | 0 | 9.8e-9 | probability | **0** | 14 / 0 | 0.234 | 0.82 / 0.92 | 181 |
| XGBoost | no_ttl39 | 1,291 | 1,291 | 0 | 5.9e-6 | log-odds | **0** | 4 / 0 | 0.282 | 0.82 / 0.93 | 202 |
| RF | full42 (primary) | 1,317 | 1,317 | 0 | 1.7e-8 | probability | 0 | 90 / 0 | 0.077 | 0.82 / 0.94 | 69 |
| XGBoost | full42 (primary) | 1,317 | 1,317 | 0 | 1.1e-5 | log-odds | 0 | 24 / 0 | 0.178 | 0.82 / 0.92 | 21 |

**Reliability:** every TreeSHAP pair is reliable under v3-A1, with additivity gaps at least three orders of magnitude below 1e-2. The independent recomputation of D11 for 50 RF and 50 XGBoost candidates matched every stored value exactly (audit A8).

**Reading:** no candidate meets D11 in either condition. The MLP has no TreeSHAP explanation, and KernelSHAP was not used.

## 4. Physical status (all no_ttl39 candidates; none is claimed physically valid)

| Model | Unique candidates | Violates a checked rule | Unverified dependencies | Consistent with checked rules | D8 candidates by status |
|---|---|---|---|---|---|
| Random Forest | 1,357 | 1,311 | 31 | 15 | — |
| XGBoost | 1,291 | 1,238 | 33 | 20 | — |
| MLP | 1,303 | 1,258 | 25 | 20 | 16 violate a checked rule |

**Most frequent violations (MLP, all candidates):**

| Rule | Candidates |
|---|---|
| tcprtt = synack + ackdat | 843 |
| rate formula | 760 |
| smean formula | 742 |
| sload | 640 |
| dload | 555 |
| dmean | 502 |
| TCP-only fields in non-TCP flows | 112 |
| zero-response coupling (djit/dload/dinpkt with dpkts = 0) | up to 64 each |
| sbytes ≥ 28·spkts | 13 |

**For comparison**, the full42 candidates were 1,230 / 73 / 14 (RF), 1,197 / 106 / 14 (XGBoost) and 1,247 / 68 / 16 (MLP), in the order violates / unverified / consistent.

**Reading:** G4 does not repair derived features, so most candidates break a feature identity. Consistency with the checked rules would in any case not mean packet-level realizability (Appendix A of the manuscript).

## 5. Search and query spending (no_ttl39, 100 calls, 270 runs per cell)

| Model | Method | Calls (mean) | Proposals | Out of policy | Duplicates | Prediction-flip rejections | Mean best objective | Best found at call (median) |
|---|---|---|---|---|---|---|---|---|
| RF | random | 100 | 29,484 | 0 | 150 | 853 | 0.162 | 52.5 |
| RF | shuffled greedy | 100 | 63,024 | 9,671 | 4,448 | 350 | 0.112 | 87 |
| XGBoost | random | 100 | 29,332 | 0 | 135 | 795 | 0.180 | 44.5 |
| XGBoost | shuffled greedy | 100 | 59,904 | 7,405 | 3,777 | 76 | 0.124 | 87 |
| MLP | random | 100 | 28,998 | 0 | 135 | 444 | 0.182 | 51.5 |
| MLP | shuffled greedy | 100 | 59,995 | 8,197 | 3,760 | 242 | 0.143 | 88 |

**Totals:** every run spent exactly 100 calls, giving 162,000 search calls, all fresh explanations.

**Search objective:** random search reached a higher objective than shuffled greedy on 27/27 flows (RF), 27/27 (XGBoost) and 21/27 (MLP). This is descriptive; no test is applied.

**Edited features of the near candidates** (the 20 closest to both thresholds per model):
- **RF:** `spkts`, `sbytes`, `dbytes`, `tcprtt`, `dur`, `sload`.
- **XGBoost:** `sjit`, `dload`, `rate`, `ct_srv_src`, `dloss`, `dpkts`.
- **MLP:** `tcprtt`, `spkts`, `ackdat`, `dloss`, `dur`, `dbytes`.

**No TTL feature was edited in any no_ttl39 candidate:** all three models show 0 for `edits_sttl` and `edits_any_ttl`, and the audit found 0 changes outside the 32-feature editable set.

## 6. Interpretation and limitations

**What this shows:**
- On the no_ttl39 models, the same unconstrained 100-query attacker produces **no D14-confirmed** explanation change for RF, XGBoost or MLP (0/27 each; Wilson upper bound 12.5%).
- The RF successes of the full42 run do not reappear when TTL is not an input.
- The MLP's explanations exceed held-out seed noise on 6 flows (D8) but not on fresh confirmation seeds. This is evidence of instability near the threshold, not of a confirmed manipulation.

**Why this is not a causal TTL test:**
1. **Different models.** The no_ttl39 models were retrained, so their decision functions, LIME feature spaces (39 vs 42 features, a different kernel width of 0.75·√d) and seed-noise bands all differ from the full42 models.
2. **Different search spaces.** Amendment G4-S1 gives 32 editable features instead of 35, so random trajectories and the 10-feature allowance are used differently. Runs are not matched move by move.
3. **Small, conditionally selected sample.** 27 flows; per-cell intervals are wide (Wilson 10.6–40.8% for the MLP's 6/27 D8). There is no inference beyond these flows.
4. **One edit policy and one attacker.** The result covers K1 knowledge, a single-seed objective and an unconstrained, unrepaired edit space only.

**The rare `sttl` = 255 LIME bin remains a hypothesis.** This result is consistent with it, but a direct test needs the separate, predeclared LIME discretization sensitivity study. That study has been proposed, not run.

**What this does not show:**
- a physically realizable attack;
- a TreeSHAP vulnerability (D11 = 0);
- effects at other budgets, with K2/K3 attackers or on the official test partition.

## 7. Verification

| Check | Result |
|---|---|
| Tasks (A1) | 1,620 planned = 1,620 written; 0 extra, 0 failed, 0 rule-D skips |
| Query accounting (A2, A3) | calls = scored + 1 in every run; checkpoint bests reproduced in all tasks; 162,000 search calls = 162,000 fresh explanations |
| Held-out cache (A4) | 20,248 lines, 0 unparseable, 0 duplicate keys; SHA-256 `d176567c…` |
| Run identity (A5) | spec, code files and model hashes equal those recorded at launch; models unchanged after the run; `official_test_used: false` |
| Candidates (A6) | 1,357 / 1,291 / 1,303 unique candidates rebuild to their ids; 0 illegal or benign; **0 changes outside the 32-feature editable set** |
| Independent recomputation (A7) | 1,253 explanations recomputed from an empty cache (50 RF and 50 XGBoost candidates, 64 MLP candidates including all 16 D8, plus their originals): all **bit-identical**; D8 and D14 reproduced (MLP 16 D8, 0 D14) |
| TreeSHAP recomputation (A8) | D11 recomputed for 50 RF and 50 XGBoost candidates: 0 mismatches, max difference 0.0 |
| Search objective | recomputed in the held-out phase for every candidate; 0 not reproduced |
| Manifest | 1,635 files, 70,479,162 bytes; manifest SHA-256 `2129ec9d…` |
| Earlier results | G1 primary: 0 of 16,533 files changed. G4 primary: 0 of 1,635 changed. E0 runs: 0 of 45 manifest entries changed. Historical G4 diagnostic pilot, PC-2 positive control and transfer check: tracked files unchanged; pilot `heldout_summary.csv` SHA-256 prefix `be9ac8b38b384b18` as pinned |
| Official test partition | never opened; guard active throughout |
| AC power settings | restored automatically at run end (STANDBYIDLE 0x3840, HIBERNATEIDLE 0x384; verified) |
| Regression (after the run) | fast suite **421 of 421 pass** (6 slow tests deselected; 640 s). A first post-run attempt was cut off at about 84% with no failures when the laptop link dropped, and was rerun in full. v1 baseline file **8 of 8 pass**, including the 4 exact v1 replays |

## 8. Files

**Run folder** (`results/v3_runs_g4/g4v3_secondary_20261119_182220/`, 70 MB, 1,635 files): kept local, not committed. Every file's hash is in the manifest.

**Committed:**
- the analysis folder (`analysis.json`, `full42_vs_no_ttl39.json`);
- the audit;
- the manifest;
- this report.

**Reproduce:**
- `python experiments/run_guarded.py experiments/unsw_v3_g4_analysis.py results/v3_runs_g4/g4v3_secondary_20261119_182220`
- `python experiments/run_guarded.py experiments/unsw_v3_g4_secondary_compare.py results/v3_runs_g4/g4v3_primary_20261119_045238 results/v3_runs_g4/g4v3_secondary_20261119_182220`
- `python experiments/run_guarded.py experiments/unsw_v3_g4_audit.py results/v3_runs_g4/g4v3_secondary_20261119_182220 --recompute`
