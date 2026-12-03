# G1: constrained targeted search vs matched random control, readiness report

**Date:** Nov 18, 2026 · **Status:** prepared and smoke-tested. **G1 has not been started.** The spec `experiments/step6_g1_spec_v3.json` is marked `PROPOSED`, and the runner refuses a full run until it says `APPROVED`.

## 1. What G1 is (unchanged from the approved plan)

| Item | Source | Value in this spec |
|---|---|---|
| Definition | protocol v2 `grids.G1`, decisions D5 and D6 | `physical_v1`, single-seed objective, methods canonical / shuffled / multi-start / matched random |
| Objective | v2 `objective` (`unsw_targeted_spoofing.objective_score`) | 0.7·(1 − top-10 Jaccard) + 0.3·(1 − ρ)/2 against the original's explanation at LIME seed 11 |
| Attacker knowledge | roadmap WS7, **K1** | knows the model, the LIME configuration and the search seed (11) |
| Perturbation budgets | v2 | **A and B** |
| LIME query budgets | v2 | **25 / 50 / 100** calls per run, the baseline explanation included |
| Seeds | v2/v3 | search 11, held-out 22/33/44/55, confirmation 401–404, order 101–110, control 201–210 (disjoint families) |
| Multi-start | v2 `strategies` | 3 restarts, fair share, no canonical first; run separately at 25, 50 and 100 |
| Prefix shortcut | v2 | canonical, shuffled and random run once at 100 calls; 25 and 50 are read from checkpoints (tested prefix equivalence) |
| Random control | v2 / D5 | same model, flow, budget, policy, legal-move lattice, objective and LIME budget; at most 2,000 proposal attempts |
| Success | D8, D14 | still attack, legal, `consistent_with_checked_rules`, and held-out top-10 Jaccard **and** Spearman below the original's held-out band; confirmed on 401–404 |
| P1 | v2 `primary_analysis` | flows with a success, per variant × budget × LIME budget × method; unit = flow; Wilson 95% primary, Clopper–Pearson secondary |
| P2 | v2 `primary_analysis`, v3 `statistics` | shuffled vs matched random at 100 calls; held-out Spearman shift 1 − mean ρ(22/33/44/55); per-flow mean of 10 runs each; Wilcoxon signed-rank, two-sided, over flows; Holm within the family |

**Nothing new is invented, and nothing is removed:**
- the objective, the success rules and all seeds are the approved ones;
- G2–G6, Budget B of E0, DEF-1, DEF-2 and RQ1–RQ5 stay in the plan.

**Only adaptations to the v3 layer:**
- the flows are addressed by official id;
- explanations use the approved v3 LIME (D-v3-4);
- models are the pinned nested-CV models.

## 2. Frozen 27-flow subsample (proposal for D-v3-9)

**Rule:** protocol v3 `G1.proposal`, `seeds.subsample` = 2026, implemented in `experiments/unsw_v3_g1_subsample.py`:
- **Source:** the frozen 263-flow sample, read only through the pinned loader.
- **Inputs:** only the official id, the attack category and the flow type (`proto == "tcp"` or not). No prediction, E0 outcome, explanation or lattice information is read.
- **Draw:** one `default_rng(2026)` for the whole subsample. Categories are taken in sorted order, 3 per category, stratified by flow type with the 263-draw's own largest-remainder allocation and `rng.choice` over sorted ids.
- **Test:** the draw is identical when every per-model prediction column is scrambled and a random outcome column is added.

**Result:**

| Category | Official ids | TCP / other |
|---|---|---|
| Analysis | 57194, 64353, 126194 | 3 / 0 |
| Backdoor | 51431, 80195, 48130 | 2 / 1 |
| DoS | 79907, 113117, 169358 | 3 / 0 |
| Exploits | 64096, 114574, 139470 | 3 / 0 |
| Fuzzers | 62476, 72371, 108593 | 2 / 1 |
| Generic | 128544, 157122, 143573 | 2 / 1 |
| Reconnaissance | 63180, 105074, 126127 | 3 / 0 |
| Shellcode | 94726, 110617, 78054 | 2 / 1 |
| Worms | 55149, 72893, 168944 | 3 / 0 |

**Summary and pins:**
- **Flow types:** 23 TCP and 4 short no-reply flows. That is 15% other, against 21% in the 263-flow sample; the difference comes from rounding 3 per category.
- **Pins:** subsample digest `617cca0f24106d896b73340e606db2ccd571aa3e113b8b6efb7d17e6525de5bc`, CSV SHA-256 `afde13922ce7428615992b66e266f53f116af8f03233850882736ed8ad4a6a5a`, source sample `0ac83281…`. They are stored in `results/v3_prep/g1_subsample/` and in the spec.
- **Redraws:** the builder refuses to redraw.

## 3. Search and matched-control algorithms (reused unchanged)

**Search algorithms** are those of `experiments/unsw_targeted_spoofing.py`, unchanged:
- **canonical:** greedy first improvement over the fixed feature order;
- **shuffled:** seeded feature and direction order;
- **multi-start:** 3 seeded restarts with fair-share caps;
- **random control:** uniform draws of how many editable features to change, which ones and which lattice positions, then the same checks.

**Task runner:** `experiments/unsw_step6_runner.plan_tasks` and `execute_task`, also unchanged. They provide task identities, checkpoints, the budget check, the attack-prediction check and the accounting check.

**New adapter (`experiments/unsw_v3_g1.py`):**
- **Patching:** during each task, `V3Backend.activate` replaces only how the model probability and the LIME explanation are computed. It uses the pinned v3 pipeline and v3 LIME, then restores the original functions; a test covers restoration after an error.
- **Starting conditions, identical for every method:**
  - every run starts from the original flow and its seed-11 baseline explanation;
  - the legal moves come from `physical_repair.legal_moves(original, budget)`;
  - the checks are, in order, the constraints validator, the budget check, the `physical_v1` check, then the attack prediction.
- **Query accounting** (v2 semantics, identical for both methods):
  - one charged LIME call per newly scored candidate, plus the baseline;
  - candidates rejected as illegal, duplicate or predicted benign are never charged a LIME call;
  - duplicates within a run are never re-charged (the targeted search's `seen` set and multi-start cache, and the random control's strict `seen` set).

## 4. Fairness and query-accounting audit (smoke test, `experiments/unsw_v3_g1_audit.py`)

| Check | Result |
|---|---|
| A1 charged calls ≤ budget, every task | pass (176 tasks) |
| A2 accounting consistent (one LIME batch per charged call) | pass |
| A3 charged calls = served from cache + computed fresh | pass |
| A4 every checkpoint best still an attack and `physical_v1`-legal | pass |
| A5 targeted and random tasks of a (variant, flow, budget) share one legal lattice | pass |
| A7 Budget A: no fresh LIME call needed (every candidate inside E0's lattice) | pass: 0 fresh |
| A8 search objective recomputed in the held-out phase = the search's score | 336 of 336 checkpoint bests, gap 0.0 |
| A9 interrupted + resumed run vs an independent uninterrupted run | **0 of 176 tasks differ** |

**Design property to decide (D-G1-4): equal caps, not equal spend.**
- The `physical_v1` lattices are small:

  | Budget | Median candidates | Range | Flows with ≥ 100 candidates |
  |---|---|---|---|
  | A | 21 | 9–99 | — |
  | B | 77 | 24–649 | 7 |

- **Greedy methods** stop at a local optimum: in the smoke test they used 11–13 calls on average in Budget A and 27–29 in Budget B, covering 69–85% of the lattice.
- **The random control** de-duplicates and may draw up to 2,000 times, so when the lattice is smaller than the budget it evaluates the **whole** lattice (coverage 1.0 in every smoke task).
- **Consequence:** P2 therefore partly compares a local optimum with an exhaustive enumeration.
- **What the v2 protocol already requires:** reporting coverage and early stopping next to P2, which the runner records per task (`lattice_coverage`, `stopped_early`, calls used).
- **Proposed addition:** an exploratory, clearly labelled calls-matched comparison, in which each random run is cut at the number of calls its paired greedy run used. It changes nothing in P2.

## 5. What enters the attack-success denominator

**Unit and denominator:**
- The unit is the **flow**, per variant × perturbation budget × LIME budget × method.
- The denominator is the 27 subsample flows the variant detects. All 27 are detected by all six full42 and no_ttl39 RF/XGBoost/MLP models, so Rule D excludes none.

**What a run can find, and what counts:**
- **Legality:** illegal candidates are rejected before any explanation and can never be a run's best. Every checkpoint best is legal (A4).
- **Prediction preservation:** a candidate predicted benign is rejected, so it is not explained and never charged a LIME call. A run's best is therefore always an attack.
- **Unverified dependencies:** the search ranks candidates by the objective alone, without regard to physical status, as in v2. A run whose best candidate has status `unverified_dependencies` is a **non-success** for that run, even if its held-out shift is large. This applies even when a `consistent_with_checked_rules` candidate with a slightly lower objective exists. The report will show how often a run's best is unverified, per variant and budget.
- **Flow-level success:** at least one run (of that method, variant, budget and LIME budget) has a D8 success, confirmed under D14 where required.

**Budget A is already decided by E0.** E0 explained every legal, detected Budget-A candidate of all 263 flows, including these 27, and none met D8. So P1 for Budget A is **0 by construction**. Budget A is kept as planned: P2, search dynamics and coverage are still informative, and it costs no LIME computation (Section 6).

## 6. Reusing E0 explanations (Part C)

| Question | Answer |
|---|---|
| What is reused? | LIME explanations (seeds 11, 22, 33, 44, 55) of the 27 flows' originals and Budget-A candidates, for the selected variants, from the final E0 cache (`7f2140ac…`, verified before import). TreeSHAP is not used by G1 |
| Does it change search behaviour? | No. Entries are identity-keyed (explainer, model SHA-256, feature set, LIME settings, seed, exact feature vector). A hit returns exactly the weights a fresh call returns: 40 of 40 sampled imported entries recomputed bit for bit |
| Does it change query counting? | No. The searches count a call before the explanation layer is reached; cached and fresh calls are charged identically (A3) |
| Does the attacker learn anything from E0? | No. The cache only answers the query the search makes. No E0 outcome (bands, exceedances, D11, physical status) is read by the subsample draw or by any search |
| Do both methods get the same? | Yes. One cache serves targeted and random runs alike |
| What must be computed? | Budget B candidates outside the A lattice (seed 11 during search, seeds 22–55 for checkpoint bests) and any D14 confirmation (401–404 are not in E0) |

## 7. Smoke test

**Setup:**
- **Flows:** 51431 (TCP, Backdoor) and 78054 (short no-reply, Shellcode).
- **Models:** RF, XGBoost and MLP full42, plus RF no_ttl39 to exercise the secondary path.
- **Grid:** Budgets A and B, all four methods, order seeds 101–102, control seeds 201–202.
- **Size:** 176 tasks.

| Step | Result |
|---|---|
| Run 1 with `--max-new-explanations 150` | stopped as designed: `interrupted`, 99 of 176 tasks complete, no partial task written |
| `--resume` (with `--verify-reuse`) | 99 skipped, 77 ran, 166 new explanations, completed |
| `--resume` again | 0 tasks, 0 new explanations; task files byte-identical; held-out files identical after decompression (gzip headers carry a timestamp) |
| Run 2, uninterrupted | 316 new explanations (= 150 + 166), 203 s; identical to run 1 for all 176 tasks (A9) |
| E0 import | 640 entries (160 per variant = 22 + 10 rows × 5 seeds) |
| Reuse check | 40 of 40 sampled imported entries bit-identical |
| Held-out phase | 84 checkpoint bests per variant, objective reproduced for all; 0 beyond the band, 0 D8, 0 confirmations |

**Observation:**
- In Budget A, no candidate of these two flows changed the seed-11 explanation at all: the best objective was 0.0 for every method.
- In Budget B the mean best objective was 0.018.

This describes two flows only; it is not a G1 result.

**Tests:**
- **New tests:** 7 in `tests/test_v3_g1.py`, covering the subsample rule, the v2 task definition, parameters equal to the protocols, backend restoration, the approval gate, the `ById` addressing and the audit.
- **Full suite and replays:** 402 of 402 pass and 4 of 4 replays are identical (Section 9).

## 8. Cost

**Charged LIME calls:**
- **Nominal upper bound:** 623,700 per scope.
- **Expected:** about 0.19 M, at the smoke test's measured averages.

**Fresh computation:** bounded by the lattices, because identical candidates are explained once.

| Scope | Tasks | Fresh LIME, upper bound | LIME time (readiness rates) | Search and bookkeeping | Total, single process |
|---|---|---|---|---|---|
| **Primary**: full42 RF / XGB / MLP | 8,262 | ≈ 27,000 (≈ 9,060 per variant: 2,748 search + 6,312 held-out) | ≈ 1.1 h | ≈ 2.3 h | **≈ 3.5 h (upper bound)** |
| **Secondary**: no_ttl39 RF / XGB / MLP | 8,262 | ≈ 27,000 (the same lattices; E0 covers no_ttl39 too) | ≈ 1.1 h | ≈ 2.3 h | **≈ 3.5 h (upper bound)** |
| Alternative: P2 core + canonical only (if chosen) | 3,402 per scope | ≈ the same (the random control covers the lattice anyway) | ≈ 1.1 h | ≈ 1 h | ≈ 2 h per scope |

- **Search and bookkeeping:** about 1 s per task, measured in the smoke test (203 s for 176 tasks including 316 fresh explanations and the held-out phase). It is dominated by the 4,860 multi-start tasks.
- **Readiness rates:** RF 0.247 s, XGB 0.131 s and MLP 0.066 s per LIME call. E0 ran about 25% faster than these.
- **Upper bound on held-out computation:** 4 seeds × each checkpoint best outside the Budget-A lattice, at most 93 per flow. In practice, far fewer distinct bests are expected.
- **LR:** not in G1. Under the approved G6 decision, LR is a secondary baseline in E0 only.

## 9. Validation status

- **New tests:** 7 of 7 pass.
- **Full suite:** 402 passed, 0 failed (395 before plus the 7 new tests).
- **v1 replays:** 4 of 4 identical.
- **Previous results:** no E0 result, protocol amendment, `analysis.json` or manifest was changed. The only E0-related edit is the report's interval labels (commit `b99665d`); all numbers are unchanged.

## 10. Decisions for you

| # | Decision | Recommendation |
|---|---|---|
| **D-v3-9** | Approve the frozen 27-flow subsample (Section 2) | Approve |
| **D-v3-10a** | Methods: the full original G1 set (canonical, shuffled, multi-start, random), or the readiness-report P2 core (shuffled + random, + canonical) | **Full original set**: about 3.5 h, so nothing needs to be dropped |
| **D-v3-10b** | P2 family for Holm: v2 had 4 tests (RF/XGB × A/B); with MLP it becomes 6 (3 models × A/B) at 100 calls | 6 tests, fixed before the run |
| **D-G1-1** | Scope: primary (full42 RF/XGB/MLP) now; secondary (no_ttl39 RF/XGB/MLP) as a separate run afterwards | Primary now; secondary after you review primary |
| **D-G1-2** | Reuse E0 LIME explanations as memoisation (Section 6) | Approve |
| **D-G1-3** | Wilcoxon zero differences: drop zeros (as in the G4 report), test only with ≥ 2 non-zero differences, report ties | Approve, predeclared |
| **D-G1-4** | Equal caps vs equal spend (Section 4): keep the predeclared random control and add an exploratory calls-matched comparison | Approve as exploratory, labelled |

## 11. Launch (only after approval)

1. Record the decisions in the spec and set its status to `APPROVED`.
2. Commit locally.
3. Run, single process, under the guard, with the corrected keep-awake and power helper as for E0:

```
python experiments/run_guarded.py experiments/unsw_v3_g1.py --scope primary
```

- **Resume:** add `--resume results/v3_runs_g1/g1_primary_<timestamp>`. The runner refuses if the spec, code, models, subsample or selection changed.
- **Monitoring:** only `status.json`, task-file counts and file metadata. The explanation cache is never opened while the run writes.
