# DEF-2-U: seed-unaware attacker against DEF-2 (Option B), results

**Date:** Nov 25, 2026.

**Result in one line:** an attacker who builds its own screen from its own alerts and seeds found **no** confirmed LIME explanation change on any of the 27 flows (0/27, Wilson 95% 0–12.5%). The reason is that the attacker's own screen rejected every candidate of the kind that defeats the deployed DEF-2. The independent audit passed.

**Label:** UNCONSTRAINED DIAGNOSTIC, Random Forest full42, G4 policy `unconstrained_g4_v1`. No candidate is claimed to be a physically realizable attack.

| Item | Value |
|---|---|
| Spec | `experiments/def2u_spec_v3.json` (def2u-v3-1), frozen with all code at `2279c28` before any DEF-2-U computation |
| Code | `def2u_attacker.py` (attacker), `unsw_def2u_draw.py` (experimenter draw), `unsw_def2u_evaluate.py` (defender evaluation and analysis), `unsw_def2u_audit.py` (independent audit), `tests/test_def2u.py` (13 tests) |
| Run | `results/v3_runs_def2u/d2u_20261125_154044/` (smoke: `d2u_smoke_20261125_153308/`, audit passed) |
| Search manifest | `search_manifest.json`, SHA-256 `6f3e9386…`, written before the deployed DEF-2 was applied |
| Audit | `audit.json`: **passed** (U1–U9) |
| Post-hoc diagnostic | `experiments/def2u_posthoc_diagnostic.py` → `posthoc_diagnostic.json` (exploratory, written after the result, read-only) |

## 1. What kind of experiment this is

**Surrogate-screen transfer, not a seed-only ablation.**
- A seed-only ablation would keep the defender's fitted transform and threshold and change only the screening seeds.
- Here the attacker fits its own transform and threshold, on its own clean alerts, with its own seeds (701–704). It then searches against that substitute screen.
- The deployed DEF-2 is applied only after the search is frozen. A success therefore measures whether a separately built screen **transfers** to the deployed one.

**Attacker knowledge (Option B):**

| May use | Must not access |
|---|---|
| The RF only through a query interface (P(attack \| x)); LIME runs on it | DEF-2 screening seeds 501–504 and 511–514 |
| The published DEF-2 method (LIME instability, empirical-CDF transform, PAC order statistic) | The deployed transform, fitted scores, `thresholds.json`, τ = 0.995 |
| The 42-feature space, the unconstrained edit policy, the 27 flows | The defender's C_fit / C_cal / V records (`parts.json`) |
| Its own 598 clean alerts, seeds 701–704, its own transform and τ′ | Any deployed score, T or flag during search or selection |
| The G4 objective at search seed 11 | Model internals, TreeSHAP of the target, held-out seeds 22–55 and 401–404 |

**Consequence for the substitute:** TreeSHAP of the target needs the model's internals, so the substitute uses the LIME statistics S1a and S1b only. This is DEF-2 as approved for models without TreeSHAP. The deployed RF screen also uses S2a/S2b, which the attacker cannot see. The rejected alternatives are recorded in the spec: S2 from target TreeSHAP; S2 via KernelSHAP; a surrogate RF.

**How separation was enforced:**
- **Code:** the attacker module imports no defender module and contains no defender path or seed. The audit and a test check this statically.
- **Runtime:** when run, the attacker installs a Python audit hook that raises on any open of a defender file or any import of a defender module. A test confirms it blocks all 7 attempted accesses.
- **Data:** the attacker's alerts are disjoint from the defender's C_fit, C_cal and V on ids, duplicate groups and vectors; they also exclude the 27 flows and the excluded set. The draw is an experimenter step and is the only code that reads `parts.json`.
- **Seeds:** 701–704 and draw seed 7701 are disjoint from every seed set in the study.
- **Freeze:** the evaluator refuses to run without the hash-checked search manifest, and refuses a second run.

## 2. Attacker calibration

**Draw:** RF alerts from the validation side, with the DEF-2 eligibility rules. Excluding the defender's parts left 8,535 attack and 376 normal pools. The draw was 100 C_fit′ + 199 C_cal′ per group (stratified by attack category for A), `default_rng(7701)`. All disjointness checks passed.

**Transform and threshold:**
- Empirical CDF of S1a and S1b on the 200 C_fit′ alerts, uncapped above the fitting maximum.
- PAC order statistic on each C_cal′ group (α 0.05, δ 0.025, k = 196 of 199). The result was τ′_A = 0.99, τ′_N = 1.0, so **τ′ = 1.0**.
- A candidate is flagged′ if T′ > 1.0, i.e. if S1a or S1b exceeds the maximum seen on the attacker's own clean alerts.
- The attacker's fitting maxima: S1a 0.304, S1b 0.125. No margin (fixed in advance).

**Cost:** 2,392 LIME calls and 9 minutes, once.

## 3. Search and evaluation

- **Search:** 27 flows × (10 greedy + 10 random-control seeds) = **540 tasks**. Each task had 500 LIME calls at 5 per candidate, so at most 99 candidates per task.
- **Volume:** 53,460 candidates evaluated; 2,094 (3.9%) were flagged′ by the substitute; 246 greedy improvements were rejected because flagged′.
- **Every task** used its full budget.
- **Evaluated set:** **2,033 unique checkpoint-best candidates** (1,171 greedy, 862 random). Every flow had at least one candidate.
- **Evaluation, run once:**
  - held-out D8 on seeds 22–55, with D14 confirmation on 401–404 for any D8 candidate;
  - the frozen deployed DEF-2 applied once to all 2,033 candidates, after checking that it reproduces the stored DEF-2 T values exactly (max difference 0).

## 4. Results

| Checkpoint (LIME calls) | 25 | 50 | 100 | 125 | 250 | **500** |
|---|---:|---:|---:|---:|---:|---:|
| Flows with a confirmed change | 0 | 0 | 0 | 0 | 0 | **0** |
| Flows with a transfer success | 0 | 0 | 0 | 0 | 0 | **0 / 27** |
| Wilson 95% | 0–12.5% | 0–12.5% | 0–12.5% | 0–12.5% | 0–12.5% | **0–12.5%** (Clopper–Pearson 0–12.8%) |

**Candidate-level:**
- 2,033 unique candidates; 0 D8; 0 confirmed; 0 transfer successes.
- 142 candidates (17 flows) moved the top-10 set beyond the held-out band, but **none** also moved the Spearman rank beyond its band, which D8 requires.
- The deployed DEF-2 flagged 8 of 2,033 (0.4%; T 1.00–1.02; argmax S1a ×7, S2b ×1).
- All 2,033 were substitute-unflagged at search time.
- Substitute T′ quartiles: 0.46 / 0.83 / 0.95. Deployed T quartiles: 0.63 / 0.67 / 0.89.

### Paired comparisons (same 27 flows; exact McNemar, descriptive only)

| Comparison | Baseline flows | DEF-2-U flows | Baseline only | DEF-2-U only | Exact p |
|---|---:|---:|---:|---:|---:|
| G4, undefended, @100 (equal candidates: 99 each) | 12 | 0 | 12 | 0 | 0.00049 |
| G2 multi-seed @300 | 11 | 0 | 11 | 0 | 0.00098 |
| DEF-2, non-adaptive (G4 candidates screened) | 6 | 0 | 6 | 0 | 0.031 |
| DEF-2-A, screen-aware, @500 (equal candidates and LIME calls) | 7 | 0 | 7 | 0 | 0.016 |
| DEF-2-A at equal LIME 25 / 50 / 100 / 125 / 250 | 2 / 3 / 5 / 5 / 6 | 0 | same | 0 | 0.5 / 0.25 / 0.063 / 0.063 / 0.031 |

The p-values describe paired differences on these 27 flows; no claim of significance beyond that is made. The baselines were recomputed from their frozen files and reproduce 12 / 11 / 6 / 7 exactly.

### Cost accounting

| | DEF-2-U | DEF-2-A (screen-aware) | G4 @100 |
|---|---|---|---|
| Candidates per task | ≤ 99 | ≤ 99 | ≤ 99 |
| LIME, search | 267,840 (54,000 objective + 213,840 substitute) | same structure (1 objective + 4 deployed-seed per candidate) | 54,000 |
| TreeSHAP, search | **0** | 1 per candidate (white-box) | 0 |
| One-time calibration | **2,392 LIME** | none (knew τ) | none |
| Model queries (detection check) | 54,548 | — | — |
| Wall time | 9 min calibration + 6.2 h search (5 processes) | — | — |

DEF-2-U and DEF-2-A are matched on candidates and LIME calls. DEF-2-A also used target TreeSHAP; DEF-2-U pays a one-time calibration. No claim is made that either method is better at unequal compute.

**Evaluation cost (defender side):** 10,300 held-out LIME explanations; 2,033 deployed screenings (8,132 LIME + 2,033 TreeSHAP); about 1.6 h.

## 5. Why zero: post-hoc diagnostic (exploratory, not pre-registered)

This was written after the result, reads only stored files, and computes no new explanation.

| Question | Answer |
|---|---|
| Did the DEF-2-U search reach G4's successful candidates? | Yes. The random-control streams are identical to G4's (audit U5), so the search evaluated **238 of G4's 304 D8 candidates** (100 of the 132 confirmed) |
| What did the substitute do with them? | Flagged **all 238** (T′ 1.02–1.13). Every one is an sttl 254→255 edit |
| What about DEF-2-A's 33 successful candidates (7 flows)? | The search reached 25 of them. The substitute flagged **all 25** (S1a ≈ 0.35 > attacker maximum 0.304, T′ ≈ 1.05). The deployed DEF-2 had passed them, just under τ (T 0.99–0.995) |
| Any 254→255 candidate among the 2,033 evaluated? | **None.** sttl was changed in 250 candidates, but only to values 37–251 (no bin crossing at 255) |

**Reading:**
- The one edit that produced confirmed explanation changes (sttl 254→255; DISC-1 showed it is required) also raises LIME's own seed instability.
- With its own seeds and alerts, the attacker sees that instability above everything in its clean sample and rejects the edit. On those candidates, the attacker's screen is **stricter** than the deployed one.
- So the zero is a **transfer failure of a conservative substitute**. It is not evidence that DEF-2 itself caught the candidates: DEF-2 flagged only 8 of the 2,033.
- An attacker that accepted some instability (a margin above its own maximum) might recover DEF-2-A's successes. That variant was not pre-registered and was **not run**; it would need its own frozen spec.

## 6. sttl dependence and physical validity

**sttl:**
- 0 confirmed candidates, so 0 with 254→255.
- No evaluated candidate contains the 254→255 edit; the substitute screened it out. This is consistent with DISC-1: without that bin crossing, no confirmed RF LIME change has been found.

**Physical status (`physical_report`, informational only):**
- 1,855 violate a checked rule; 133 have unverified dependencies; 45 are consistent with the checked rules.
- No candidate is claimed realizable, and real-flow or packet validity is not claimed (captures deferred).

## 7. Independent audit (separate code): passed

| Check | Result |
|---|---|
| U1 pins | Spec, code, model, DEF-2 thresholds and parts unchanged. G4 (1,635 files), G2 (559), DEF-1 (31), DEF-2-A (577) and DISC-1 (33) re-hashed: unchanged |
| U2 separation | No disallowed import, no defender seed or path literal. Attacker alerts disjoint from the defender's (ids, groups, vectors) and from the excluded set. All are RF alerts on the validation side, one per group. Seeds disjoint |
| U3 substitute | τ′ and both group thresholds recomputed with own ECDF and exact binomial: equal. 10 calibration alerts re-explained fresh: max difference 2.2e-16 |
| U4 tasks | 540 tasks: 0 accounting errors, 0 T′/flag′ mismatches, 0 checkpoint mismatches, 0 substitute-flagged bests, 0 policy or detection violations |
| U5 streams | Random control identical to G4 (26,730 evaluations). Greedy identical to G4 up to the first rejected flagged′ improvement (21,863 evaluations) |
| U6 fresh search | 10 sampled evaluations recomputed from fresh LIME: max difference 5.6e-17 |
| U7 evaluation | D8/D14 and success recomputed for all 2,033: 0 mismatches. No D8 candidate, so no flag check was needed there. For 20 random others re-screened fresh: scores within 1.1e-16; T differs by up to 0.02 (tie sensitivity, reported under the AU-1 rule; flag agreement is required only for D8 candidates) |
| U8 bands | Noise bands of all 27 originals equal G4's |
| U9 analysis | Flow counts, Wilson intervals, McNemar p recomputed: 0 mismatches. Baselines 12 / 11 / 6 / 7 reproduced |

## 8. Regression and integrity

| Check | Result |
|---|---|
| Full test suite (`pytest`) | **505 passed** (492 earlier + 13 new DEF-2-U tests), 8 min |
| G4 primary / secondary and E0-A integrity helper | All files match (G4 primary 1,635; E0-A 6 / 12 / 27); audit and analysis status unchanged |
| Validation and official-test artifacts (P1, P2, P3, raw data) | All checks true; the official test partition was not read |
| Run manifests: G1 (16,533 files), E0-A, E0-B (381), G2 (559), DEF-1 (31), DEF-2-A (577), DISC-1 (33) | 0 mismatches |
| DEF-2 frozen screen | `thresholds.json` and `parts.json` hashes unchanged (audit U1); the deployed screen reproduced the stored DEF-2 T values exactly before use |
| Model | RF full42 SHA-256 unchanged after the run |

E0, G1, G4, G2, DEF-1, DEF-2, DISC-1 and Budget B are unchanged.

## 9. What this does and does not show

**Shows:**
- With Option B knowledge, the pre-registered seed-unaware attack failed completely: 0/27 flows, upper bound 12.5%.
- The DEF-2-A result (7/27) depended on knowing the deployed screen. A screen rebuilt from the attacker's own data rejected exactly the edits that had evaded DEF-2.

**Does not show:**
- that DEF-2 resists every seed-unaware attacker: a less conservative substitute was not tested;
- anything about other models, explainers or edit policies;
- physical realizability.

**Limitations:**
- The attacker's alerts come from the same distribution as the defender's (favouring the attacker).
- The substitute omits the S2 statistics.
- The flow is the unit of analysis, with 27 flows.

## 10. Updated priorities (until Nov 30)

1. Adaptive DEF-1, only if time and resources allow (approved conditionally on Nov 24).
2. Paper v4 from audited results only, when approved. The papers are unchanged.
3. Deferred: KernelSHAP for the MLP; original pcaps (after Nov 30). The five-minute video remains a separate pending requirement.
