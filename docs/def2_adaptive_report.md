# Adaptive DEF-2: a screen-aware attacker against the frozen DEF-2 screen (results)

## Status and labels

This is an **UNCONSTRAINED DIAGNOSTIC** run under the G4 policy `unconstrained_g4_v1`, using an **ADAPTIVE, SCREEN-AWARE ATTACKER**.
- No candidate is evidence of a physically realizable network or packet-level attack.
- All 33 successful candidates use the sttl 254 → 255 edit and violate a checked physical rule.
- The IDS model and its predictions are unchanged, so detection performance is unchanged by construction.

| Item | Location |
|---|---|
| Specification (`def2-adaptive-v3-1`) | `experiments/def2_adaptive_spec_v3.json` |
| Runner | `experiments/unsw_def2_adaptive.py` |
| Analysis | `experiments/unsw_def2_adaptive_analysis.py` |
| Independent audit | `experiments/unsw_def2_adaptive_audit.py` |
| Tests (10) | `tests/test_def2_adaptive.py` |
| Run | `results/v3_runs_def2_adaptive/d2a_20261124_000207/` |

The specification, runner, analysis, audit and tests were frozen and committed in 1d8097d before any search.

**Run timing (local time):**
- Search: Nov 23, 18:02 – Nov 24, 02:14, in 5 parallel shards.
- Held-out phase: 02:28–03:14.
- Exploratory secondary phase: 03:41–03:57.

## 1. Design (frozen before computation)

**Defence.** The DEF-2 Random Forest screen runs exactly as deployed in `results/v3_runs_def2/def2_20261120_065635`:
- Same code (`unsw_v3_def2.py`, SHA-256 pinned).
- Same screening seeds 501–504 and the same TreeSHAP background.
- Same fitted transform and the same frozen threshold τ = 0.995, read from `thresholds.json` (pinned) and never re-fitted.
- Because T is an empirical CDF over 200 fitting alerts, T > 0.995 holds exactly when at least one score is at or above its maximum on the fitting set.
- Before searching, every search shard and the held-out phase re-screened stored G4 candidates. They reproduced DEF-2's stored T values exactly (difference 0.0).

**Attacker A-S (white-box, Kerckhoffs setting).** The attacker knows everything G4 knows plus the complete screen: seeds, explainers, transform and τ. It can therefore evaluate the defender's flag exactly.
- It never sees the held-out seeds 22–55 or the confirmation seeds 401–404.
- The objective is the G4 objective at LIME seed 11.
- **Constraint:** a candidate can be accepted by greedy, or selected as a checkpoint best, only if it is unflagged.
- **Cost:** every evaluated candidate costs 5 LIME calls (1 for the objective, 4 for screening) plus 1 TreeSHAP explanation.
- **Budget:** 500 LIME calls, i.e. 99 candidates, the same as G4 at 100 calls. Checkpoints are at 25, 50, 100, 125, 250 and 500 calls.

**Search methods.** Both methods reuse the G4 seeds unchanged: shuffled greedy with order seeds 101–110 and random control with control seeds 201–210. That gives 540 tasks over the 27 frozen flows.
- Random control keeps G4's 2,000-attempt limit, so it evaluates exactly G4's proposals. It differs from G4 only in which candidate is selected (the best unflagged one).
- Greedy follows G4 until the first improvement that it rejects because the screen flags it.

**Success.** A candidate succeeds if it meets confirmed D8 (held-out D8 and D14 confirmation) and is not flagged by a fresh, defender-side re-screen. A flow succeeds if any of its checkpoint-best candidates succeeds (the G4/G2/DEF-2 rule).

**Baselines** (read only and hash-checked):
- Undefended G4 (confirmed D8).
- Non-adaptive DEF-2: the same G4 checkpoint candidates with their frozen DEF-2 flags.

**Statistics.** Flow-level Wilson and Clopper–Pearson 95% intervals (n = 27) and exact McNemar tests on paired flows. All are descriptive; no test was declared confirmatory.

## 2. Primary result

The table gives flow-level success at equal candidate evaluations: 99 candidates per run, either method.

| Condition | Flows (of 27) | Wilson 95% |
|---|---:|---|
| Undefended G4 @ 100 calls | 12 | 27.6–62.7% |
| Non-adaptive DEF-2 (G4 @ 100, unflagged) | 6 | 10.6–40.8% |
| **Adaptive attacker @ 500 calls** | **7** | **13.2–44.7%** |

**Paired comparisons:**
- **Adaptive vs non-adaptive DEF-2:**
  - 6 flows succeed in both.
  - 1 flow (94726) succeeds only for the adaptive attacker; none succeeds only for the non-adaptive one.
  - McNemar p = 1.0.
- **Adaptive vs undefended G4:**
  - 7 flows succeed in both.
  - 5 flows (51431, 63180, 72371, 72893, 78054) succeed only without the defence.
  - McNemar p = 0.0625.

**Answer to the question.**
- **Yes, the adaptive attacker bypasses DEF-2 on 7 of 27 flows (26%).** Each of these flows has a candidate that is confirmed on unseen seeds and that the frozen screen does not flag.
- **Defence performance barely changes compared with the non-adaptive attacker:** 7 flows against 6, a difference of one flow, well inside the intervals.
- **DEF-2 keeps most of the protection it showed non-adaptively.** Under the adaptive attacker, 5 of the 12 undefended flows remain blocked.

## 3. Budgets and methods

Flow-level success counts (of 27 flows) at each checkpoint:

| Checkpoint | Adaptive: greedy | Adaptive: random | Adaptive: either | Non-adaptive DEF-2 (either) | Undefended G4 (either) |
|---|---:|---:|---:|---:|---:|
| 25 calls (4 candidates) | 0 | 2 | 2 | 5 (G4@25) | 11 (G4@25) |
| 50 calls (9) | 0 | 3 | 3 | 6 (G4@50) | 10 (G4@50) |
| 100 calls (19) | 0 | 5 | 5 | 6 (G4@100) | 12 (G4@100) |
| 125 calls (24) | 0 | 5 | 5 | 5 (G4@25, 24 candidates) | 11 |
| 250 calls (49) | 2 | 5 | 6 | 6 (G4@50, 49 candidates) | 10 |
| 500 calls (99) | 5 | 6 | 7 | 6 (G4@100, 99 candidates) | 12 |

- **Equal candidates:** at 24, 49 and 99 candidates, adaptive success equals or slightly exceeds the non-adaptive DEF-2 result (5 vs 5, 6 vs 6, 7 vs 6).
- **Equal LIME calls:** the adaptive attacker does worse, because screening costs it 4 extra LIME calls per candidate. At 100 calls it reaches 5 flows against 6 for non-adaptive DEF-2 and 12 for undefended G4; greedy reaches 0.
- **Random control:** this is G4's own proposal stream, selecting the best unflagged candidate. It reaches the same 6 flows as filtering G4 after the fact.
- **Greedy:** the screen-aware greedy reaches 5 flows, the same count as non-adaptive greedy, though one flow differs. It rejected 181 improvements because they were flagged.
- **D8 vs confirmed:** at 500 calls, 10 flows have an unflagged D8 candidate, but only 7 pass the D14 confirmation.

## 4. Candidate level (descriptive; candidates cluster within flows)

**Evaluated in the search:** 53,460 candidates. The search-time screen flagged 2.9% of them: 4.8% for random control and 1.0% for greedy.
- Triggering score of the flagged candidates: S1a 941, S1b 599, S2b 20.
- Among candidates with an objective above 0.3, 17.8% were flagged.

**Checkpoint candidates:**

| Stage | Unique candidates |
|---|---:|
| All checkpoint candidates | 2,031 |
| Meet D8 | 55 |
| Confirmed on seeds 401–404 | 33 |
| Unflagged by the defender re-screen (adaptive success) | 33 |

- The defender re-screen covered 105 candidates: all 55 D8 candidates plus 50 random others. All T values were reproduced exactly and none was flagged.
- **TTL dependence:** all 33 successes use sttl 254 → 255; no D8 candidate lacks it. All 33 violate a checked physical rule.
- **Distribution:** 24 successes come from random control and 9 from greedy. By flow: 55149 has 9, 105074 has 7, 79907 has 6, 157122 and 168944 have 4 each, 110617 has 2 and 94726 has 1.
- **Successes sit at the threshold.** τ − T is 0.0 at minimum and 0.005 at the median: at least one score lies just below its maximum on the fitting set.
- **Held-out top-10 Jaccard of successes:** median 0.75, so the explanation change is substantial.
- **Distance to D8 at 500 calls:** the median best Jaccard margin is 0.068, and 18 flows have a positive Jaccard margin. D8 also needs the Spearman condition.

## 5. Exploratory: the same screen with other seeds

This analysis is **exploratory**. The seeds were declared in the spec and are used nowhere else. The calibration guarantee does not cover these seeds.

The same transform and τ were applied with screening seeds 511–514:

| Set | Flagged | Flows with an unflagged candidate |
|---|---:|---:|
| Adaptive successes | 33 / 33 | 0 of 7 |
| G4 confirmed candidates | 116 / 132 (100 / 132 with 501–504) | 8 of 12 |
| Clean attack alerts V_A | 0 / 200 | — |
| Clean normal alerts V_N | 2 / 200 | — |

Every adaptive success is flagged once the screening seeds change, while the clean false-alarm rate stays at the calibrated level (2 of 400). The adaptive bypass depends on knowing the deployed screening seeds: the successes sit right at the boundary of the seed-specific screen.

**This does not show that randomised seeds defend.** Three reasons:
1. The adaptive successes were selected to lie just below τ at seeds 501–504, so regression to the mean alone predicts many flags with new seeds.
2. The non-adaptive G4 candidates still leave 8 flows with an unflagged candidate under seeds 511–514.
3. An attacker who does not know the seeds could optimise against the expected screen; that attacker was not run.

A randomised-seed DEF-2 would need its own calibration and its own adaptive test.

## 6. Computation cost

| Measure | Value |
|---|---:|
| Search LIME calls | 267,840 (540 tasks × 496) |
| Search TreeSHAP calls | 53,460 |
| Held-out / confirmation LIME calls (cached) | 10,550 |
| Re-screen | 105 candidates (420 LIME, 105 TreeSHAP) |
| Secondary screenings | 565 candidates (2,260 LIME, 565 TreeSHAP) |
| Attacker cost per candidate | 5 LIME + 1 TreeSHAP (G4: 1 LIME) |
| Wall time per candidate, 5 processes in parallel | 2.75 s median |
| Screening share of that, 5 processes in parallel | 2.31 s |
| Screening, single process (defender re-screen) | 1.30 s median (DEF-2 measured 1.39 s) |
| Search wall time | about 8.2 h with 5 shards (about 29,400 s per shard; about 272 s per task) |
| Held-out phase | 43 min |
| Re-screen | 2.3 min |
| Secondary | 15 min |

## 7. Independent audit

`experiments/unsw_def2_adaptive_audit.py` recomputes the results independently. It has its own hashing, ranking, Jaccard, Spearman, objective, noise band, D8/D14, checkpoint selection, policy check, screening scores, transform, Wilson intervals and McNemar test. It shares only the LIME and TreeSHAP explainer construction with the runner.

**First audit run, kept as `audit_run1_before_AU-1.json`.** It passed everything except A8, the fresh recomputation of 10 sampled candidates.
- The objective and all four screening scores agreed with the stored values.
- T differed by 0.005 or 0.02 on 3 sampled candidates, none of which met D8.
- **Diagnosis** (scripts and logs in `logs/`): the audit's own scores differ from DEF-2's by at most 1.1e-16. S1a and S1b take discrete values that coincide with tied fitting values, so a one-ulp difference moves the empirical-CDF count across the ties.
- **For all 55 D8 candidates,** including every success, the own-implementation T equals the defender's exactly and no flag changes.

**Audit amendment AU-1 (Nov 24, after the first audit run; committed in 73e3b56).**
- A8 now passes on the objective and the screening scores (tolerance 1e-12). It reports the T difference as tie sensitivity.
- New check A8b recomputes every D8 candidate's screen from fresh explanations and requires no flag disagreement.
- No result, criterion or threshold was changed.

**Results of the amended audit** (`audit.json`): **ok**.

| Check | Result |
|---|---|
| A1 pins; G4 primary (1,635), G2 (559) and DEF-1 (31) files against their manifests; DEF-2 files; model | all match |
| A2 tasks and query accounting (calls = 1 + 5 × evaluations ≤ 500; one TreeSHAP per evaluation) | 540 tasks, 0 errors |
| A3 checkpoint bests recomputed as best unflagged | 0 mismatches, 0 flagged bests |
| A4 policy membership and P(attack) ≥ 0.5 | 0 violations |
| A5 random-control stream equal to G4 (changes and seed-11 objective) | 26,730 evaluations, 0 tasks differ |
| A6 greedy trajectory equal to G4 up to the first rejected flagged improvement | 23,419 evaluations, 0 tasks differ |
| A7 T and flag from stored scores, own transform, all 53,460 evaluations | 0 mismatches |
| A8 fresh LIME/TreeSHAP objective and screening scores (10 samples) | max diff 1.1e-16; T tie sensitivity 0.02 (informational) |
| A8b fresh screen of every D8 candidate (55) | max score diff 1.1e-16, max T diff 0.0, 0 flag disagreements |
| A9 D8/D14 from cached weights (2,031), re-screen equals search T (105), success recomputed | 0 mismatches |
| A10 noise bands equal G4's | 27 flows, 0 mismatches |
| A11 flow counts, intervals, McNemar; G4 baselines 10/9/12; non-adaptive DEF-2 flags 100/132 | 0 mismatches; all reproduce |

## 8. Limitations

- **Unconstrained only.** Every success relies on sttl 254 → 255 and violates a checked physical rule. Under `physical_v1` no constrained success exists to defend against.
- **Random Forest only, 27 flows.** Wide intervals; McNemar tests are descriptive.
- **One attacker design.** It screens every candidate (no lazy screening) and uses G4's methods and objective. An attacker that screens only improving proposals, or optimises a margin to τ, could do better per call.
- **The attacker knows the exact screening seeds.** The exploratory result (§5) shows the successes depend on them. A seed-unaware attacker was not run.
- **Successes sit on the threshold.** The decision is exact for the frozen code (reproduced by the defender re-screen and by the audit's own implementation for every D8 candidate). Tie sensitivity at discrete score values is a property of the DEF-2 transform worth stating.
- **Detection and false-alarm cost are unchanged** from DEF-2. Clean false alarms with 501–504 were 1–2 per 200 (DEF-2 report).
- **Not compared head-to-head with DEF-1.** It is a different mechanism; the DEF-1 transfer evaluation showed that averaging does not reduce success at all.

## 9. Legitimate comparisons

- **With undefended G4 and non-adaptive DEF-2:** same flows, policy, objective, search seeds and held-out criteria. Compared at equal candidate evaluations (primary) and equal LIME calls.
- **With G2 and DEF-1:** descriptive only.

## 10. Integrity

- **Earlier runs:**
  - The G4 primary (1,635 files), G2 (559) and DEF-1 (31) runs match their manifests (audit A1).
  - The DEF-2 thresholds, evaluation and score files match their pinned hashes.
  - `g4s_final_verify.py` reports 0 mismatches for E0, G1, G4 primary and G4 secondary.
  - `validation_verify.py` reports ALL_OK.
- **Official test partition:** never opened; every process ran under `experiments/run_guarded.py`.
- **Model:** the pinned RF model hash is unchanged after the run.
- **Regression suite:** 480 passed.
- **Large caches:** `heldout_cache.jsonl` and `tasks/` (540 files) are kept locally; their hashes are in `results/v3_runs_def2_adaptive/d2a_file_manifest.json`.
