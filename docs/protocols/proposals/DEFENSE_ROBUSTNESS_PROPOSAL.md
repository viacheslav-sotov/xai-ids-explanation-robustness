# Proposal P3: defense robustness, with an adaptive DEF-1 attacker (DEF-1-A) and a seed-unaware DEF-2 attacker (DEF-2-U)

**Status:** PROPOSED, not frozen. Nothing has been run. After approval, each part gets its own spec (`def1_adaptive_spec_v3.json`, `def2_unaware_spec_v3.json`), with code, tests and audit committed before the first search call.

**Feedback point served (provisional):** point 8 (defense; matched comparison). The existing defense results are DEF-1 (non-adaptive transfer only) and DEF-2-A (a screen-aware attacker that knows the screening seeds). Neither tests:
- an attacker who optimizes against DEF-1;
- an attacker who knows DEF-2's design but **not** its seeds.

## Common design (identical to DEF-2-A unless stated)

| Item | Value |
|---|---|
| Label | **UNCONSTRAINED DIAGNOSTIC** (`unconstrained_g4_v1`). No candidate is a realizable network attack |
| Model, flows | RF full42 (pinned); the same 27 flows as G4, G2, DEF-1 and DEF-2-A |
| Search | G4 shuffled greedy (order seeds 101–110) and random control (control seeds 201–210): 540 tasks, as in DEF-2-A |
| Objective | G4's: 0.7(1 − J10) + 0.3(1 − ρ)/2 against the original. The explanation it is computed on differs per attacker (below) |
| Budget | 500 LIME calls per task; checkpoints 25/50/100/125/250/500. **Every LIME call is charged.** The original's baseline is charged too |
| Candidates at checkpoints | 4/9/19/24/49/99, the same as DEF-2-A, because both attackers pay 5 LIME calls per candidate |
| Fair comparisons | **Equal LIME calls:** for example, at 100 calls, against G4@100. **Equal candidates:** 99 candidates, against G4@100 (about 99 candidates) |
| Never known to the attacker | Held-out seeds 22–55, confirmation 401–404, DEF-1 band and confirmation groups B1–B4 and C1–C4, DEF-2 screening seeds 501–504 (for DEF-2-U) |
| Frozen baselines (read only, hash-checked) | Undefended G4 (12/27 flows); DEF-1 transfer (G4@100: 13/27); DEF-2 non-adaptive (6/27); DEF-2-A (7/27) |
| Execution | 5 shards over a deterministic task list, under `run_guarded.py`, resumable; append-only task files; per-shard manifest |
| Statistics | Flow-level counts with Wilson 95%; exact McNemar against each frozen baseline (descriptive); candidate counts descriptive |

**New seeds:**
- DEF-2-U surrogate seeds 701–704;
- DEF-1-A uses none.

Both are disjoint from every seed set in the study (checked by a test): 11–55, 66/77, 101–110, 201–210, 301–345, 401–445, 501–514, 601–604, and the benchmark seeds 9001–9010.

## A. DEF-1-A: adaptive attacker against the five-seed average

- **Question:** if the attacker optimizes the explanation the analyst actually sees (E_D, the mean LIME over seeds 301–305), on how many of the 27 flows does a defended success remain?
- **Defended success** is DEF-1's own measure, unchanged:
  - B1–B4 band and shift;
  - confirmation by C1–C4.
- **Attacker knowledge:** model, LIME settings, policy and the display seeds 301–305 (white-box, Kerckhoffs). The attacker does not know B1–B4 or C1–C4, so it cannot fit to the evaluation seeds. This mirrors G4, where search seed 11 is separate from the held-out seeds.
- **Cost:** 5 LIME calls per candidate, plus 5 for the original's E_D.
- **Evaluation:** DEF-1's frozen evaluation code (`unsw_def1` band and shift functions, unchanged) is applied to every unique checkpoint-best candidate. That means 20 B calls, plus 20 C calls for defended-D8 candidates.
- **Primary comparison:** DEF-1-A @ 500 calls (99 candidates) against the DEF-1 transfer result on G4@100 (13/27) and undefended G4 (12/27).
- **Secondary:** the equal-calls curve.

## B. DEF-2-U: seed-unaware attacker against the frozen DEF-2 screen

- **Question:** if the attacker knows the screen's design, the TreeSHAP explainer and background, the fitted transform and τ = 0.995, but not the screening seeds 501–504, how many flows are confirmed (D8 + D14) **and** unflagged by the true screen?
- **Attacker:** the DEF-2-A attacker, unchanged, except that it computes the screen with its own **surrogate seeds 701–704**.
  - It accepts a candidate only if the surrogate T ≤ τ.
  - It uses no safety margin (fixed now).
  - Cost: 5 LIME (1 objective + 4 surrogate) + 1 TreeSHAP per candidate, as in DEF-2-A.
- **Defender evaluation:** every checkpoint-best candidate is screened with the **true seeds 501–504** (frozen transform and τ). D8/D14 use 22–55 and 401–404.
- **Primary measure:** flows with a confirmed candidate that the true screen does not flag.
- **Reported alongside:**
  - surrogate-vs-true disagreement: candidates the attacker accepted but the screen flags, and the reverse;
  - the exploratory re-screen with 511–514, as in DEF-2-A.
- **Known prior evidence:** in DEF-2-A, all 33 confirmed candidates were flagged by the fresh seeds 511–514. This predicts a low success rate, but it was observed after the fact and is not a test.

## Cost estimates (measured basis)

| Part | Search | Evaluation | Wall time with 5 shards |
|---|---|---|---|
| DEF-2-U | Identical to DEF-2-A: 267,840 LIME + 53,460 TreeSHAP. DEF-2-A measured 8.2 h | About 45 min (DEF-2-A held-out phase: 43 min) plus about 20 min true screen and re-screen | **≈ 9.5 h** |
| DEF-1-A | 267,840 LIME, no TreeSHAP. 0.222 s single (benchmark) × 1.6 parallel slowdown / 5 shards | Up to about 2,000 unique checkpoint bests × 20–40 calls, about 60 min sharded | **≈ 6.5–7 h** |

These assume the laptop is used for nothing else heavy. Two 5-shard jobs **cannot run at the same time**: free RAM fell to 1.7 GB with 6 processes.

## Integrity (both parts)

- **Before the search:** spec, runner, analysis, audit and tests are committed. The smoke run uses 2 flows × 2 seeds × 50 calls. Frozen DEF-1, DEF-2 and DEF-2-A inputs are hash-checked.
- **Reproduction gates:**
  - DEF-2-U: the runner re-screens stored G4 candidates with 501–504 and must reproduce the stored T values exactly, as DEF-2-A did.
  - DEF-1-A: the runner recomputes E_D for 10 stored DEF-1 vectors and must reproduce them exactly.
- **Equivalence test:** with call cost 1 and the defense switched off, the new search functions must reproduce G4's search exactly (as `tests/test_def2_adaptive.py` does).
- **Independent audit** (separate code):
  - recompute objectives, checkpoint bests, screen T values (with AU-1's tie rule declared in advance), D8/D14 and the defended measures;
  - recount the call budgets;
  - check the file manifests.
- **Frozen results unchanged:** results go to new folders, `results/v3_runs_def1_adaptive/` and `results/v3_runs_def2_unaware/`.
