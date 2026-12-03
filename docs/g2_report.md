# G2: multi-seed attacker in the Random Forest G4 diagnostic setting, results

## Status and labels

**UNCONSTRAINED DIAGNOSTIC.** No result here is evidence of a physically realizable network or packet-level attack, and no physical-feasibility claim is made.

**Specification, frozen before any result:**
- `experiments/step6_g2_spec_v3.json` with amendment G2-A1, committed as 8f6da1c.
- Analysis and audit code committed as a902c91, also before any result.

**Run:** `results/v3_runs_g2/g2_20261123_160123/`. Search ran Nov 23, 10:01–13:32 local, in 5 parallel shards; the held-out phase ran 13:38–14:45.

**Scripts:**
- runner: `experiments/unsw_v3_g2.py`;
- analysis: `experiments/unsw_v3_g2_analysis.py`;
- independent audit: `experiments/unsw_v3_g2_audit.py`;
- tests: `tests/test_v3_g2.py`.

## 1. Question and design

**Question:** does an attacker who optimizes the explanation change averaged over three attacker-visible LIME seeds produce changes that pass the held-out D8 test and the fresh-seed D14 confirmation more often than G4's single-seed attacker?

**Attacker objective:**
- **G2:** the protocol v2 `multi_seed_k3` objective, the mean over seeds 11, 66 and 77 of `0.7·(1−top-10 Jaccard) + 0.3·(1−ρ)/2`.
- **G4:** the same objective at seed 11 only.

**Evaluation seeds:** both attackers are judged only on seeds they never used:
- held-out seeds 22, 33, 44 and 55 (D8);
- confirmation seeds 401–404 (D14).

**Setting:**
- **Model:** the pinned Random Forest with all 42 features.
- **Flows:** the frozen 27-flow subsample used by G1 and G4.
- **Policy:** `unconstrained_g4_v1` (up to 10 of 35 features, each changed by at most 50%; derived features are not recomputed).
- **Searches:** shuffled greedy (order seeds 101–110) and random control (control seeds 201–210).
- **Tasks:** 540 = 27 flows × 20 runs.

**Query accounting:**
- Every candidate costs 3 LIME calls, and the three baseline explanations count against the budget.
- Each task ran up to 300 calls, with checkpoints at 25, 50, 75, 100, 150 and 300.
- G2's checkpoints at 25, 50 and 100 calls match G4's checkpoints in LIME calls. There, G2 has evaluated 7, 15 and 32 candidates, against G4's 24, 49 and 99.
- G2's checkpoints at 75, 150 and 300 calls match G4's 25, 50 and 100 in candidates evaluated (24, 49 and 99).

**Amendment G2-A1, documented before the run, compared with protocol v2 G2:**

| Element | Protocol v2 G2 | Here | Justification |
|---|---|---|---|
| Policy | `physical_v1` | unconstrained G4 policy | Under `physical_v1` Budget A, E0 exhaustively found no D8 success, which fixes the G2 result there |
| Models | RF, XGBoost, MLP | Random Forest only | Only the Random Forest had G4 successes |
| Budget | 25/50/100 calls | 300 calls with six checkpoints | Allows both budget comparisons |
| TreeSHAP | — | not computed | Not part of the G2 question |

The thresholds, seeds, flows and criteria are those of G4, unchanged.

## 2. Volume

| Quantity | Count |
|---|---:|
| Search tasks | 540 (all used the full 300 calls) |
| Search LIME explanations | 162,000 (not cached, as in G4) |
| Held-out-phase LIME explanations (cached) | 16,555 |
| Unique checkpoint candidates | 2,130 |
| Candidates meeting D8 | 348 |
| Candidates confirmed (D14) | 148 |

In the held-out phase, every multi-seed objective was recomputed from cached explanations, and all 2,130 matched exactly (largest gap 0).

## 3. Flow-level success (confirmed D8), n = 27, Wilson 95% (Clopper–Pearson 95%)

| Checkpoint (calls) | Candidates per run | Shuffled greedy | Random control | Either |
|---|---|---|---|---|
| G2 @ 25 | 7 | 1 (0.7–18.3%) | 6 (10.6–40.8%) | 6 (10.6–40.8%) |
| G2 @ 50 | 15 | 2 (2.1–23.4%) | 10 (21.5–55.8%) | 10 (21.5–55.8%) |
| G2 @ 75 | 24 | 3 (3.9–28.1%) | 10 (21.5–55.8%) | 10 (21.5–55.8%) |
| G2 @ 100 | 32 | 7 (13.2–44.7%) | 11 (24.5–59.3%) | 11 (24.5–59.3%) |
| G2 @ 150 | 49 | 6 (10.6–40.8%) | 11 (24.5–59.3%) | 11 (24.5–59.3%) |
| **G2 @ 300** | **99** | **9 (18.6–52.2%; C–P 16.5–54.0%)** | **11 (24.5–59.3%; C–P 22.4–61.2%)** | **11 (24.5–59.3%; C–P 22.4–61.2%)** |
| G4 @ 25 | 24 | 3 (3.9–28.1%) | 10 (21.5–55.8%) | 11 (24.5–59.3%) |
| G4 @ 50 | 49 | 6 (10.6–40.8%) | 9 (18.6–52.2%) | 10 (21.5–55.8%) |
| **G4 @ 100** | **99** | **10 (21.5–55.8%)** | **9 (18.6–52.2%)** | **12 (27.6–62.7%; C–P 25.5–64.7%)** |

**Recomputed G4 figures:** the G4 numbers come from the frozen G4 files and equal the G4 report (10, 9 and 12 flows at 100 calls).

**Why a flow can stop counting:** a flow can drop out between checkpoints, because a later, higher-scoring best can replace an earlier confirmed one. This is the same rule as in G4.

**Flows with at least one D8 candidate (unconfirmed):** 16 of 27 for G2 at 300 calls, and 16 for G4 at 100 calls.

## 4. Comparison with G4: paired by flow, descriptive

Exact two-sided McNemar test on the discordant flows; no correction for multiple comparisons.

| Pair | Method | G2 | G4 | Both | G2 only | G4 only | p |
|---|---|---:|---:|---:|---:|---:|---:|
| Equal candidates: G2@300 vs G4@100 (**primary**) | either | 11 | 12 | 11 | 0 | 1 | 1.0 |
| | shuffled greedy | 9 | 10 | 8 | 1 | 2 | 1.0 |
| | random control | 11 | 9 | 9 | 2 | 0 | 0.5 |
| Equal candidates: G2@150 vs G4@50 | either | 11 | 10 | 10 | 1 | 0 | 1.0 |
| Equal candidates: G2@75 vs G4@25 | either | 10 | 11 | 10 | 0 | 1 | 1.0 |
| Equal LIME calls: G2@100 vs G4@100 | either | 11 | 12 | 11 | 0 | 1 | 1.0 |
| | shuffled greedy | 7 | 10 | 6 | 1 | 4 | 0.375 |
| | random control | 11 | 9 | 9 | 2 | 0 | 0.5 |
| Equal LIME calls: G2@50 vs G4@50 | either | 10 | 10 | 9 | 1 | 1 | 1.0 |
| Equal LIME calls: G2@25 vs G4@25 | either | 6 | 11 | 6 | 0 | 5 | 0.0625 |

**Flow overlap:** the 11 G2 flows at 300 calls are a subset of G4's 12 flows; G4 additionally succeeded on flow 72371.

**Candidate level** (descriptive; candidates cluster within flows):

| | G2 | G4 |
|---|---|---|
| D8 candidates per unique candidate | 348 / 2,130 = 16.3% | 304 / 1,317 = 23.1% |
| Median held-out top-10 Jaccard of confirmed candidates | 0.742 | 0.742 |
| Median per-flow best margin below the Jaccard band | 0.100 (G2 @ 300) | 0.114 (G4 @ 100) |

## 5. Dependence on TTL and physical status

**TTL dependence:**
- Every G2 candidate that met D8 (348 of 348) raised sttl from 254 to 255, as in G4 (304 of 304).
- None of the 1,659 G2 candidates without that edit met D8.

**Physical status of the 148 confirmed candidates:**
- 142 violate a checked rule and 6 have unverified dependencies; none is consistent.
- Over all 2,130 candidates, 35 are consistent with the checked rules, and none of those met D8.

**Not realizable:** the sttl edit would require packets to arrive with TTL 255 rather than 254, which depends on the network path. Nothing here shows that the edit is realizable.

## 6. Interpretation

**Main result:**
- Averaging the attacker's objective over three seeds did not increase the number of flows with a confirmed explanation change.
- At equal candidate evaluations, G2 reached 11 of 27 flows against G4's 12 of 27; the intervals overlap almost completely.
- At equal LIME calls, G2 is handicapped by evaluating three times fewer candidates. It was lower early on (6 against 11 flows at 25 calls) and similar by 100 calls (11 against 12).

**The sttl mechanism is unchanged:**
- Every successful change again required sttl 254 → 255.
- Both attackers found the edit on essentially the same flows.
- This is consistent with the rare-bin explanation: a candidate that jumps into LIME's almost empty sttl bin changes the explanation under any seed, so knowing the search seed adds little.

**What G2 changes for the threat model:** the G4 result does not depend on the attacker knowing LIME's search seed. An attacker without that knowledge, who averages over seeds, achieves a comparable success rate on these flows.

**The random-control effect:** it is mostly a selection effect.
- The random control evaluates exactly the same proposal stream in G2 and G4 (verified in the audit), so G2's 11 versus G4's 9 random-control flows at 99 candidates reflect only which candidate the multi-seed objective selected as best.

**No test was predeclared.** The comparisons are descriptive; no p-value is below 0.05, and none is interpreted.

## 7. Limitations

- **Diagnostic setting:** unconstrained edits only; no realizable attack and no physical validity are shown.
- **Scope:** one model (Random Forest, 42 features), 27 flows, 10 + 10 search seeds and one set of attacker seeds (11, 66, 77). Seed 11 is shared with G4, so G2's attacker is not seed-free; it averages over a set that includes G4's seed.
- **Not tested:**
  - **XGBoost, MLP and the models without TTL:** they had no confirmed G4 successes; G2 says nothing about them.
  - **Original protocol setting:** G2 under `physical_v1` Budget B.
- **Comparison design:**
  - **Sample size:** with 27 flows the intervals are wide (a difference of one flow is about 4 percentage points).
  - **Checkpoint rule:** flow-level success depends on the checkpoint-best rule; confirmed changes can be lost when a later best replaces an earlier one.
  - **Budget pairing:** the equal-candidate comparison pairs G2's 300-call checkpoint with G4's 100-call run. The 300-call budget is an amendment (G2-A1) to the protocol's 25/50/100 calls, justified and frozen before the run.
- **Defense:** DEF-1 (LIME averaged over seeds 301–305) was not evaluated, although G2 is its intended adaptive attacker.

## 8. Independent audit

**Audit (`experiments/unsw_v3_g2_audit.py`):** separately implemented ranking, Jaccard, Spearman, objective, noise band, D8/D14, checkpoint selection, policy check, Wilson and McNemar code. It shares only the LIME explainer construction with the runner. Run under the guard on Nov 23, 2026 (`audit.json`, `ok: true`).

| Check | Result |
|---|---|
| B1: spec base-protocol pins, run-header code hashes, model SHA-256, G4 primary run files against their manifest | pass (G4 unchanged) |
| B2: query accounting for all 540 tasks (calls = 3 × (evaluations + 1) ≤ 300, in steps of 3) | 0 errors |
| B3: checkpoint bests recomputed from every task history (6 checkpoints) | 0 mismatches |
| B4: policy membership of every checkpoint candidate (editable and frozen features, ≤ 10 changed, relative change ≤ 0.5) | 0 violations |
| B5: random-control proposal stream identical to G4 for the same control seed and flow | 26,730 evaluations compared, 0 mismatches |
| B5: prefix property (attempt limit never binding before a checkpoint) | 0 violations |
| B6: multi-seed objective recomputed from fresh LIME explanations for 60 sampled evaluations | largest difference 2.8e-17 |
| B7: D8 and D14 recomputed from cached held-out and confirmation weights for all 2,130 candidates | 0 D8 mismatches, 0 confirmation mismatches |
| B8: noise bands of the 27 originals compared with G4's | 0 mismatches |
| B9: flow-level counts, Wilson intervals and McNemar p recomputed; G4 at 100 calls = 10 / 9 / 12 as in the G4 report | 0 mismatches |

**Other checks:**
- **Unit tests:** `tests/test_v3_g2.py` (7 tests) shows that, with a single seed, the G2 search functions reproduce G4's search functions exactly. It also checks the accounting, the prefix property and the independence of the random-control proposal stream from the objective.
- **Full regression suite:** 465 passed.
- **Earlier experiments:** the existing integrity verification of E0, G1 and G4 passed after the run (see section 9).
- **Official test partition:** never opened; every process ran under the guard.

## 9. Integrity of earlier experiments

**Integrity of earlier runs:** the existing verification (`g4s_final_verify.py`) was rerun after G2, with these results:

| Run | Files checked | Mismatches |
|---|---:|---:|
| E0 (3 executions) | 6 / 12 / 27 | 0 |
| G1 | 16,533 | 0 |
| G4 primary | 1,635 | 0 |
| G4 secondary | 1,635 | 0 |

The G4 secondary audit's `audit_ok` flag still reads true.

**Other checks:**
- **P1 and RQ5:** not touched.
- **Models:** the Random Forest model hash was unchanged after the run (`abda2ca0…`).
- **This run's files:** `results/v3_runs_g2/g2_file_manifest.json` records the SHA-256 of all 559 files. The 540 task files and `heldout_cache.jsonl` are kept outside Git because of their size, as for G4.
