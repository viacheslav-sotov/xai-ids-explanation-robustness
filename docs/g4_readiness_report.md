# G4 v3: unconstrained diagnostic positive control, readiness report

**Date:** Nov 18, 2026 · **Status:** prepared and smoke-tested. **G4 v3 has not been started.** The spec `experiments/step6_g4_spec_v3.json` is marked `PROPOSED`, and the runner refuses a full run until it says `APPROVED`.

## Part A: G1 preserved

- **G1 primary record:** all 16,533 files match the committed SHA-256 manifest, and HEAD was `df5fdbe` with no tracked file modified before this work.
- **Report and analysis:** `docs/g1_primary_report.md` and `analysis.json` are unchanged. They already contain everything Part A asks for:
  - the frozen six-test Holm family;
  - the two significant comparisons (RF A Holm p = 0.012, XGBoost A Holm p = 0.020), with their tiny effects (mean shift differences of about 0.001 or less) and the unequal spending behind them;
  - Budget A (known zero from E0) kept separate from the new Budget B search result;
  - the calls-matched comparison labelled exploratory.
- **G1 secondary (no_ttl39):** stays planned in the spec and is refused by the runner without approval. It has not been started.

## 1. What G4 tests

**Question:** can the predeclared D8 criterion be triggered on the pinned v3 models and the frozen flows when the physical constraints are relaxed? D8 requires that the held-out top-10 Jaccard **and** Spearman fall below the original's own seed band, and D14 confirms it on new seeds. Everything else stays the same as G1: the LIME seeds, the objective and the 100-call query budget.

**Two conditions G4 does not change:**
- **The query budget:** 100 calls, as in G1, so G4 is not "more search".
- **The criteria:** D8 and D14 are the same code (`unsw_targeted_heldout.evaluate_candidates`) as in E0 and G1.

**What it changes, compared with `physical_v1`:**

| | `physical_v1` Budget A | `physical_v1` Budget B | G4 `unconstrained_g4_v1` (original policy, unchanged) |
|---|---|---|---|
| Editable features | `sbytes`, `spkts` | `sbytes`, `spkts` | **35 numeric features** (all except `proto`, `service`, `state`, `is_ftp_login`, `ct_ftp_cmd`, `ct_flw_http_mthd`, `is_sm_ips_ports`), including TTL, timing, window, loss and count features |
| Direction | increase only | increase only | both directions |
| Size per feature | ≤ 10% (1% grid) | ≤ 25% (1% grid) | ≤ 50% of max(1, \|value\|); greedy steps 10/25/50%; random uniform(0, 50%] |
| Features changed at once | ≤ 5 | ≤ 10 (aggregate cap 1.5) | ≤ 10 |
| Derived features (`smean`, `rate`, `sload`, …) | repaired by formula | repaired by formula | **edited independently, never repaired** |
| Legal candidates per flow | 9–99 (median 21) | 24–649 (median 77) | effectively unbounded (continuous) |
| Still classified as attack | required | required | required |
| Range | observed training range | observed training range | observed training range; integer features rounded |

**What G4 can and cannot show:**
- Because G4 changes several conditions at once (decision D7), it is an **upper-bound diagnostic**. It cannot attribute any difference to one specific constraint.
- **A G4 success is never evidence of a physically realizable network or packet-level attack.** Every candidate is labelled `consistent` / `unverified` / `violates_checked_rule` and is never called physically valid.

**What is preserved:**
- **Code:** the original protocol `step6-g4-diagnostic-1` and its code `experiments/unsw_step6_g4.py` are reused unchanged. Their SHA-256 values (`b582ca04…` and `05430bf4…`) equal those recorded by the historical pilot, and a test checks this.
- **History:** the historical pilot run is untouched, and its files were verified before and after every step.

## 2. Historical pilot vs new v3 experiment (kept separate)

| | Historical pilot (Nov 17) | v3 G4 (proposed) |
|---|---|---|
| Models | v2 RF `4e49f17d…`, v2 XGBoost `83a34c61…` | v3 nested-CV RF, XGBoost, MLP full42 (pinned) |
| Explainer | v2 LIME (sub-train statistics, 42 features) | v3 LIME (training side, the model's own features) |
| Flows | 10 v2 pilot flows | the frozen v3 27-flow subsample |
| Finding | XGBoost: 3 confirmed diagnostic successes, all on one flow (validation position 15741 = official id 74771, every one editing `sttl`); RF: 0; TreeSHAP D11 meets_both: 0 | not run |
| Pooling | never pooled with v3 | — |

## 3. Sample: the same 27 flows as G1 (proposal for D-G4-1)

- **Pins:** the same pins as G1 (`617cca0f…`, CSV `afde1392…`), loaded through the same verified loader.
- **Why these flows:**
  1. They were drawn from id, category and flow type only, before any E0, G1 or G4 outcome existed.
  2. The protocol v3 G4 proposal names this subsample.
  3. Every flow can be compared directly with its own G1 and E0 results (constrained vs unconstrained, RQ2).
  4. No new flows need to be selected.
- **Rule D:** all 27 are detected by all three primary models, so the denominator is 27 per cell.

## 4. Proposed spec (`experiments/step6_g4_spec_v3.json`)

**Primary scope:** RF, XGBoost and MLP full42.

**Search** (the original G4 definition):

| Setting | Value |
|---|---|
| Methods | shuffled greedy (order seeds 101–110) and matched random control (control seeds 201–210, 20 attempts per call) |
| Search seed | LIME seed 11 |
| Query budget | 100 calls per run |
| Checkpoints | 25 / 50 / 100 |
| Held-out seeds | 22–55 |
| Confirmation seeds | 401–404 |

The original G4 has no canonical or multi-start method, and none is added.

**Success:**
- **D8 diagnostic:** still an attack, within the policy, and below the band on both held-out measures. As in the original G4, there is no physical condition.
- **D14:** confirmation on 401–404.
- **Unit:** the flow, with Wilson 95% (primary) and Clopper–Pearson (secondary) intervals.

**TreeSHAP D11** (RF, XGBoost; proposal D-G4-4):
- reported as a **separate diagnostic**, never pooled with or equated to D8;
- its own SHAP-vs-LIME reference threshold;
- numerical reliability per amendment v3-A1.

RQ5 stays descriptive.

**Predeclared zero-success rule:** if no flow reaches confirmed D8 in any primary cell, the report says exactly that, for these models, flows, policy and 100 calls. It adds the distance to the threshold (each best candidate's held-out Jaccard and Spearman against its band) and the positive-control results. No threshold, seed, budget or policy changes after results.

**Extensions** (each needs its own approval):
- **no_ttl39 RF/XGBoost/MLP:** TTL edits cannot move these models, so this shows how much a G4 success depends on TTL. All three historical successes, and the one smoke-test band exceedance, edited `sttl`.

## 5. Positive-control validity (Part C)

**Two separate checks, kept apart from any new estimate:**

| Check | What it tests | Result |
|---|---|---|
| **PC-1 Pipeline fixture** (`tests/test_v3_g4.py`) | Synthetic explanations far beyond the seed band are flagged by the shared D8/D14 code, and identical-to-original explanations are not | **pass** (both directions) |
| **PC-2 Historical replay** (`experiments/unsw_v3_g4_positive_control.py`) | The three confirmed pilot successes and three non-success controls of the same flow are re-explained **from scratch**, with the original v2 XGBoost model, v2 LIME, original policy keys and seeds, then re-scored | **pass:** 51 of 51 recomputed explanations bit-identical to the pilot's saved ones (max difference 0.0); 3 of 3 successes recognized, 3 of 3 controls rejected; objectives reproduced; all still attacks; pilot files unchanged |

**PC-2 details:**

| Candidate | Held-out top-10 Jaccard | Band minimum | Held-out Spearman | D8 / D14 |
|---|---|---|---|---|
| success 1 | 0.516 | 0.538 | 0.565 | yes / yes |
| success 2 | 0.492 | 0.538 | 0.553 | yes / yes |
| success 3 | 0.516 | 0.538 | 0.554 | yes / yes |
| control 1 | 0.575 | 0.538 | 0.608 | no / no |
| control 2 | 0.603 | 0.538 | 0.614 | no / no |
| control 3 | 0.613 | 0.538 | 0.624 | no / no |

**Contamination and scope:**
- **No contamination:** the replay uses only v2 artifacts and writes only to `results/v3_prep/g4_positive_control/`. Flow 74771 is not in the v3 sample.
- **Proof scope:** PC-1 and PC-2 show that the pipeline *can* recognize a success and does so on a real known case. They say nothing about how often success occurs on the v3 models; that is the new G4 experiment's job.

**Optional transfer check (decision D-G4-7):**
- **Clean:** flow 74771 lies on the v3 **validation** side, so the v3 models never trained on it.
- **What it would do:** re-score the three historical candidates under the v3 XGBoost model, which costs about 40 LIME calls.
- **Limit:** the candidates were chosen *because* they succeeded under v2, so the check is outcome-selected. It could only be reported as descriptive and never counted.

**How to read the outcome:**
- **If G4 succeeds:** D8 can be triggered on the v3 models once edits are large and unrestricted. E0's and G1's zero results then reflect the `physical_v1` edit space, not an insensitive criterion. G4 still cannot say *which* constraint matters (D7), and it implies nothing about packet-level attacks.
- **If G4 fails (zero confirmed):** under this policy and 100 queries, LIME on the v3 models was not moved beyond seed noise. This is not a sign of a broken pipeline, because PC-1 and PC-2 show the criterion fires on a real case. It does not rule out larger edits, more queries, other attacker models or other explainers. The distance-to-threshold table shows how close the search came.
- **Either way,** thresholds stay as predeclared.

## 6. Smoke test

**Setup:**
- **Flows:** 51431 (TCP) and 78054 (short).
- **Models:** RF, XGBoost and MLP full42.
- **Runs:** order seed 101 and control seed 201, at the original G4 smoke budget of 25 calls, with TreeSHAP D11 on.
- **Size:** 12 tasks.

| Step | Result |
|---|---|
| Run with `--max-new-explanations 100` | stopped as designed, `interrupted`, 4 of 12 tasks complete |
| `--resume` | 4 skipped, 8 ran, completed |
| Independent uninterrupted run | **identical** to the resumed run: 0 of 12 tasks differ, and all 12 output files (checkpoints, held-out, per-seed, bands, TreeSHAP columns) are identical after decompression |
| Query accounting | every run spent exactly its 25-call cap (calls = scored candidates + baseline); the unconstrained space never runs out, so **equal caps are also equal spending**, unlike G1 |
| Legality | every checkpoint best re-checked: within `unconstrained_g4_v1` and still attack |
| Objective | recomputed in the held-out phase for every candidate: reproduced |
| Physical labels | 11 of 12 candidates `violates_checked_rule`, 1 `unverified_dependencies` |
| TreeSHAP | additivity gaps about 1e-8; every pair reliable; D11 reported separately |
| Observation (2 flows, 25 calls, not a result) | one RF candidate (9 edited features incl. `sttl`) exceeded the band on both measures but **failed D14 confirmation** |

**Tests:**
- **New G4 tests:** 8 of 8 pass (pinned original definition, unchanged parameters, same flows as G1, approval gate, policy legality, PC-1 fixture, PC-2 result).
- **Full suite and replays:** 411 of 411 pass and 4 of 4 replays are identical (Section 9).

## 7. Cost (primary scope, single process)

| Part | Calls | Time (upper bound: readiness rates) | Time (E0-measured rates) |
|---|---|---|---|
| Search: 1,620 runs × 100 calls (every run spends its cap) | 162,000 LIME (54,000 per model) | RF 3.7 h + XGB 2.0 h + MLP 1.0 h = **6.7 h** | ≈ 5.1 h |
| Held-out: ≤ 4,941 unique candidates incl. originals × 5 seeds | ≤ 24,700 LIME | ≈ 1.0 h | ≈ 0.8 h |
| D14 confirmation (only candidates beyond the band) | worst case ≤ 19,800 LIME, expected small | expected minutes | |
| TreeSHAP D11 (RF, XGBoost) | ≤ 3,300 TreeSHAP | ≈ 20 min | |
| **Total** | | **≈ 8 h** (+ up to about 1 h if many candidates need confirmation) | **≈ 6 h** |

- **Memory:** search explanations are not cached, and the held-out cache holds at most about 25,000 entries (about 40 MB on disk). Expected RAM is under 1.5 GB; 5.7 GB is free.
- **Storage:** task files with full search histories take about 25 KB each, plus the held-out files: about 100 MB. 119 GB is free.
- **The no_ttl39 extension:** about the same again (≈ 6–8 h), only after a separate approval.

## 8. Official test partition

Never opened. Every G4 and positive-control process runs under `experiments/run_guarded.py`, with the guard active and the identity lock on. `official_test_used` is false in every status file.

## 9. Validation status

- **Full fast suite:** 411 passed, 0 failed (403 before plus the 8 new G4 tests).
- **v1 replays:** 4 of 4 identical.

## 10. Decisions for you

| # | Decision | Recommendation |
|---|---|---|
| **D-G4-1** | Sample: the same frozen 27 flows as G1 (Section 3) | Approve |
| **D-G4-2** | Scope: primary full42 RF/XGBoost/MLP now; no_ttl39 extension only after review | Approve |
| **D-G4-3** | Search: the original G4 definition unchanged (shuffled greedy + matched random, 10 + 10 seeds, 100 calls, checkpoints 25/50/100, 20 attempts per call) | Approve |
| **D-G4-4** | Include TreeSHAP D11 for RF/XGBoost as a separate diagnostic with v3-A1 reliability (≈ 20 min) | Include |
| **D-G4-5** | Predeclared reading: P1 per flow (Wilson / Clopper–Pearson); targeted vs random **descriptive only**, with no inferential family (as in the original G4, whose paired tests were labelled exploratory); zero-success rule as in Section 4 | Approve |
| **D-G4-6** | Accept PC-1 and PC-2 (both passed) as the pipeline positive control | Accept |
| **D-G4-7** | Optional transfer check: the three historical candidates under the v3 XGBoost model, labelled descriptive and never counted | Optional; my recommendation is to run it, since it is cheap and clean, but it adds no inferential weight |

## 11. Launch (only after approval)

1. Record the decisions in the spec, set `status` to `APPROVED` and `approved_scopes` to `["primary"]`, and add `with_treeshap_d11` per D-G4-4.
2. Commit locally.
3. Run under the guard with the same single-process, keep-awake and power-restore procedure as E0 and G1:

```
python experiments/run_guarded.py experiments/unsw_v3_g4.py --scope primary
```

- **Resume:** `--resume results/v3_runs_g4/g4v3_primary_<timestamp>`. The runner refuses if the spec, code, models or selection changed.
- **Monitoring:** process state, `status.json` and file metadata only.
