# Amendment G4-S1: G4 secondary scope on the no_ttl39 models

**Date:** Nov 19, 2026 · **Approved by:** Viacheslav Sotov · **Scope:** the G4 v3 secondary scope only (no_ttl39 Random Forest, XGBoost and MLP) · **Recorded in:** `experiments/step6_g4_spec_v3.json` (`amendments[G4-S1]`)

## The change

**Editable features:**
- The original `unconstrained_g4_v1` list is restricted to the features the no_ttl39 models actually read.
- That leaves **32 editable features instead of 35**: `sttl`, `dttl` and `ct_state_ttl` are removed.
- Task records name the policy `unconstrained_g4_v1+model_features`.

**Why:** the no_ttl39 models never read the TTL features.
- In the G4 primary run, 27–37% of scored proposals touched a TTL feature.
- On a no_ttl39 model such edits would spend LIME calls that cannot change the prediction or the explanation, and use part of the 10-feature allowance.
- They would also create candidates that differ only in features the model ignores.

**How it is enforced:**
- The runner refuses the secondary scope unless this amendment is approved.
- It also refuses if any model's editable list includes a feature the model does not read, or differs from the 32-feature list recorded here.
- For full42 models, the restriction is the identity: the original policy object is used unchanged.

## What is unchanged

- **Sample and models:** the frozen 27-flow sample (ids and hashes) and the pinned no_ttl39 model files and hashes.
- **Search methods:** shuffled greedy and matched random, with the 100-call cap and checkpoints 25/50/100.
- **Seeds:** order 101–110, control 201–210, search 11, held-out 22/33/44/55, Part B 11–55, confirmation 401–404.
- **Search mechanics:**
  - step sizes 0.1/0.25/0.5 and uniform(0, 0.5];
  - the 50% per-feature bound;
  - at most 10 changed features;
  - 20 attempts per call.
- **Objective and prediction preservation:** the objective at LIME seed 11, and prediction preservation (attack probability ≥ 0.5).
- **Success criteria:** D8/D14 criteria and bands, and TreeSHAP D11 for RF and XGBoost as a separate diagnostic under v3-A1.
- **Query accounting:** one charged LIME call per scored proposal, plus the baseline.
- **Earlier work:** the original G4 protocol and the G4 primary run, analysis and report are not modified.

## Consequences for interpretation

- **Search space:** the candidate space and the random trajectories differ from the primary run, which uses a permutation of 35 features and different random draws. Runs are therefore not matched move by move with the full42 runs.
- **What the comparison is:** a model-feature-aware secondary comparison between **distinct model conditions**. It is **not a causal test that isolates TTL**: the no_ttl39 models were retrained, and their LIME feature spaces differ.
- **No pooling:** primary and secondary results are never pooled.

## Code fix approved with it

- **The bug:** the run finalization and the audit identified a model by splitting the variant name at its last underscore. This failed for `*_no_ttl39`.
- **The fix:** both now use the explicit (model, feature set) pair, via `unsw_v3_g4.split_variant`.
- **Tests:** regression tests cover all six variant names.

## Pre-launch checks

All results are in `results/v3_prep/g4_secondary_checks/checks.json`.

| Check | Result |
|---|---|
| Primary replay with the amended code (6 full42 tasks, flow 79907) | 6/6 task records identical; 15 held-out rows and 102 cached explanations exactly equal to the primary run |
| No-TTL smoke (3 models × 2 methods × flows 51431/78054, 100 calls) | every run 100 calls, checkpoints 25/50/100; policy 32 features for all three models; 0 scored proposals change a TTL feature |
| Interruption and resume | interrupted after 250 new explanations, then resumed; task files and every output byte-identical to an uninterrupted run |
| Analysis, full42-vs-no_ttl39 comparison and audit on the smoke run | all run; audit A1–A8 with recomputation: 170 explanations bit-identical, 0 mismatches, 0 changes outside the editable set |
| Tests | fast suite 421/421 (18 G4 tests); v1 baseline 8/8 including the 4 exact replays |
| Earlier results | G1 0/16,533 and G4 primary 0/1,635 files changed; E0 final cache and pilot unchanged; official-test guard active |

**One outcome seen during testing:** the smoke run covered 2 of the 27 flows and had no D8 candidate. This is a test of the pipeline, not a result. It changed no setting, since every setting was fixed before the smoke run.
