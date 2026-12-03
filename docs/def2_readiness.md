# DEF-2: readiness for the non-adaptive evaluation

**Date:** Nov 20, 2026.

**Status:**
- the protocol is approved and frozen (section 11);
- the draw and calibration phases are authorized;
- the evaluation phase awaits a separate approval.

**What exists:**
- the runner `experiments/unsw_v3_def2.py` and its unit tests `tests/test_v3_def2.py`;
- a smoke run on stand-in data (section 9).

**What has not happened:**
- no flow has been drawn into C_fit, C_cal or V;
- no screening score has been computed on the calibration pool.

**Sources of the rules:**
- `docs/defense_calibration_cp2_cp3_rev.md` (revision 2);
- `docs/defense_calibration_protocol_draft.md` (DD-1 … DD-10, CP-1, CP-4);
- `docs/def2_feasibility_report.md` (measured counts and timing).

The runner implements these as written. Wherever an implementation detail is not fixed by those documents, it is listed in section 10 as a decision.

## 1. The rules as specified

**CP-2b, sizes (per model and stratum, counted in deduplicated flows):**

| Tier | Eligible pool | C_fit / C_cal / V |
|---|---|---|
| Full | ≥ 499 | 100 / 199 / 200 |
| Reduced | 299–498 | 50 / 149 / 100 |
| Minimum | 180–298 | split 1 : 2 : 2 (floor; remainder to V), so C_cal ≥ 72 |
| Infeasible | < 180 | no primary threshold for that model |

**Measured:** all three models are at the **full** tier in both strata (A: 8,900–9,075; N: 793–979 distinct vectors). Each model therefore screens 2 × (100 + 199 + 200) = 998 clean alerts.

**CP-3a, threshold rule:**
- **PAC order statistic per stratum g ∈ {A, N}:** k_g is the smallest k ≤ n_g with P(Bin(n_g, 1 − α) ≥ k) ≤ δ_g, and τ_g = T_(k_g) on C_cal,g.
- **Parameters:** α = 0.05, δ_A = δ_N = 0.025.
- **Order statistics:** k = 196 for n_g = 199, the full tier (the unit test checks 199→196, 149→147, 72→72, 71→infeasible).
- **Deployed threshold:** τ = max(τ_A, τ_N). An alert is flagged if T(x) > τ (strict).
- **Claimed guarantee:** with probability ≥ 0.95 over the calibration draw, the false-alarm rate is ≤ 5% in each stratum. This holds only under assumptions E1–E3: i.i.d. draws from the deduplicated validation-side clean-alert pool, T fixed before C_cal, and deterministic scores.

**CP-3c, statistic T:**
- **Scores per alert** (screening LIME seeds 501–504):
  - **S1a** = 1 − mean pairwise top-10 Jaccard over the four LIME explanations;
  - **S1b** = (1 − mean pairwise Spearman ρ) / 2;
  - **S2a** = 1 − top-10 Jaccard between TreeSHAP and the mean of the four LIME explanations (RF and XGBoost);
  - **S2b** = (1 − Spearman ρ between TreeSHAP and the mean LIME explanation) / 2 (RF and XGBoost).
- **Transform:** u_j(x) = F̂_j(s_j(x)) + max(0, s_j(x) − max over C_fit of s_j), and T = max_j u_j.
- **Fitting:** F̂_j is the empirical CDF on C_fit. A score that is constant on C_fit is recorded as degenerate and can flag only values above the constant.
- **Infeasible stratum:** no threshold for that model; α and δ are never relaxed.

## 2. False-alarm definition and reporting (DD-7)

- **What counts as a false alarm:** a flag on a **clean, unmodified alert**. It is reported separately for the two kinds of clean alerts, never pooled:
  - **V_N:** untouched false-positive normal alerts (200 per model);
  - **V_A:** untouched detected attacks (200 per model).
- **Per stratum:** flagged / 200, with Wilson 95% and Clopper–Pearson intervals.
- **Operational rate:** the CP-3 guarantee bounds each stratum separately, so it also bounds any mixture. A rate weighted by the measured validation-side alert mix (normal flows are 3.6–4.4% of alerts) may be shown as one extra row, labelled "validation-side alert mix". Neither the balanced 50/50 design nor the deduplicated pools reflect real traffic proportions or duplicate frequencies.

## 3. How the parts stay disjoint

1. **Pools** (per model, per stratum): clean validation-side flows with P(Attack) ≥ 0.5, after these exclusions:
   - the exclusion set X (the frozen 263-flow sample; the 10 v2 pilot flows, which include 74771) and every flow in the same identical-vector group;
   - **(audit A-4)** every validation flow that equals an X flow on all features outside those `physical_v1` touches (`sbytes`, `spkts`, `smean`, `dmean`, `rate`, `sload`, `dload`, `tcprtt`). Such a flow could coincide with an E0 or G1 lattice candidate;
   - then deduplication to one flow per identical feature-vector group (the lowest official id).
2. **Draw:** `numpy.random.default_rng(7301)`, a fresh generator per model and stratum. Parts are drawn in the order C_fit, C_cal, V, each from what is left of the pool. A is stratified by `attack_cat` (largest-remainder allocation in proportion to what is left); N is a simple random draw.
3. **Audit before any score:**
   - **A-1:** parts pairwise disjoint by id and by vector hash.
   - **A-2:** no X id.
   - **A-3:** no vector shared with the training side.
   - **A-5:** guard active.
   - **A-6:** alerts recomputed with the pinned model.
   - **A-7:** composition recorded.
   - **A-8:** `parts.json` hashed and checked by the later phases.
   - Deduplication makes A-1 by vector hash equivalent to disjointness of identical-vector groups.
4. **Phase separation:**
   - `calibrate` scores only C_fit and C_cal, then freezes `thresholds.json` with its hash.
   - `evaluate` refuses to run if `parts.json` or `thresholds.json` has changed. Only then does it score V and the candidates, and it re-fits nothing.

## 4. Information used, and what would be available at deployment

| Input | Used for | Available at deployment? |
|---|---|---|
| Pinned full42 model, its LIME explainer (training-side statistics), TreeSHAP with the pinned 100-row training background | scores of every alert | yes; the same artefacts the IDS and its explainer already need |
| The alert's own 42 features | scores | yes |
| Stored C_fit score distributions and τ | T and the flag decision | yes; computed offline before deployment |
| Validation-side labels (Attack / Normal) | only to stratify C_fit, C_cal and V, and to report per stratum | not needed at deployment: the screen never uses the label of the alert being screened |
| Official test partition | **not used**; the guard is active in every phase | — |
| G4 candidates and their stored D8/D14 outcomes | only to report detection; never used for T or τ | — |

## 5. Separate result sets (never pooled)

| Set | Size | Role | Reported as |
|---|---|---|---|
| V_N: untouched normal alerts | 200 per model | false-alarm estimate | flagged / 200 [Wilson, CP] |
| V_A: untouched detected attacks | 200 per model | false-alarm estimate on clean attack alerts | flagged / 200 [Wilson, CP] |
| G4 primary RF D14-confirmed candidates | 132 candidates on 12 flows | detection of confirmed manipulations | see section 6 |
| G4 primary RF D8-only candidates | 172 (304 − 132) | detection of unconfirmed exceedances | flagged / 172, reported separately |
| The 27 original flows (unmodified) | 27 per model | descriptive flag rate on the attack sample | flagged / 27 |
| G4 secondary MLP no_ttl39 D8 candidates | 16 on 6 flows, **none confirmed** | **not screened**: a different model (MLP no_ttl39) that would need its own calibration | recorded as not evaluated |

XGBoost and the full42 MLP have no D8 candidate in G4, so only their clean-alert sets and the 27 originals are screened.

## 6. Non-adaptive screening criterion (RF, G4 primary)

- **Candidate level:** a confirmed candidate x′ is **caught** if T(x′) > τ.
  - **Estimand:** caught / 132 confirmed candidates, with a Wilson interval. The candidates are clustered within 12 flows, so this rate is descriptive.
- **Flow level (primary):** a flow remains a **successful manipulation after screening** if at least one of its D14-confirmed candidates is not flagged.
  - **Without defense:** 12/27 flows.
  - **With defense:** (flows with ≥ 1 unflagged confirmed candidate) / 27.
  - The defense's reduction in attack success is the drop from 12/27 to that count. It is reported with flow-level Wilson intervals.
- **Non-adaptive:** the candidates were found without knowledge of the screen. An attacker who knows τ (DD-8) is **not evaluated**, so the result is an upper bound on what the screen achieves against that attacker.
- **D8-only candidates and the MLP no_ttl39 candidates** are never counted as successful attacks.

## 7. Planned cost

**Basis:** the measured times per screening (RF 1.33 s, XGBoost 0.54 s, MLP 0.27 s; `docs/def2_feasibility_report.md`).

| Phase | Screenings | Predicted |
|---|---|---|
| draw | 0 (pool construction, hashing, audit) | about 1–2 min |
| calibrate (C_fit + C_cal, 598 per model) | RF 598, XGBoost 598, MLP 598 | about 13 + 5.5 + 2.7 ≈ 21 min |
| evaluate (V 400 per model + 27 originals; RF also 304 candidates) | RF 731, XGBoost 427, MLP 427 | about 16 + 4 + 2 ≈ 22 min |
| **Total** | about 3,400 | **about 45 min** of screening; **1–1.5 h** wall time including model and explainer loading, at BelowNormal priority |

Section 9 checks this estimate against the smoke run.

## 8. Launch commands (after approval)

All three are run from the repository root, under the official-test guard:

```
.venv\Scripts\python.exe experiments\run_guarded.py experiments\unsw_v3_def2.py --phase draw
.venv\Scripts\python.exe experiments\run_guarded.py experiments\unsw_v3_def2.py --phase calibrate --run results\v3_runs_def2\def2_<stamp>
.venv\Scripts\python.exe experiments\run_guarded.py experiments\unsw_v3_def2.py --phase evaluate  --run results\v3_runs_def2\def2_<stamp>
```

**Checkpoints:** each phase can be stopped after it finishes, and its output reviewed (`parts.json`, then `thresholds.json`) before the next phase starts. Nothing is overwritten: the draw creates a new run folder, and calibrate refuses to run if thresholds already exist.

## 9. Smoke test

**Command:** `--smoke`. **Output:** `results/v3_prep/def2_smoke/smoke_20261120_052409/`. **Wall time:** 295 s.

**What it ran:** all three phases on **stand-in data only**.
- Frozen-sample attack flows were split into fake "A" and "N" pools. No calibration-pool flow was touched.
- Sizes were C_fit 10 + 10, C_cal 20 + 20 and V 10 + 10 per model; α was loosened to 0.2 so that n = 20 is feasible.
- RF also screened 6 G4 candidates; each model screened 5 original flows.

**Its flag counts are meaningless and are not results.** It checked that:
- the draw, the audit and the hashes are written;
- the calibrate phase freezes thresholds, and the evaluate phase verifies both hashes before scoring;
- PAC k = n = 20 at α = 0.2, as expected;
- the transform and the deployed τ = max(τ_A, τ_N) are computed;
- the candidate rebuild, the flow-level aggregation and the separate result sets work;
- no SHAP reliability problem occurred.

**End-to-end time per screening** (including candidate rebuild and bookkeeping):

| Model | Calibrate (60 screenings) | Evaluate | Per screening |
|---|---|---|---|
| RF | 86.1 s | 45.1 s (31 screenings) | 1.44–1.45 s |
| XGBoost | 33.3 s | 13.9 s (25) | 0.555 s |
| MLP | 17.0 s | 7.0 s (25) | 0.28 s |

**Estimate check:** applied to the full plan (RF 1,329, XGBoost 1,025, MLP 1,025 screenings), these give about 32 + 9.5 + 5 ≈ **47 min** of screening, plus about 1 min of loading per phase. **The 1–1.5 h estimate holds** at BelowNormal priority with the laptop otherwise idle.

## 10. Decisions requiring approval

| ID | Decision | Proposed |
|---|---|---|
| CP-3a (final) | PAC rule, α = 0.05, δ_A = δ_N = 0.025, τ = max, strict ">" | approve as specified |
| CP-3c | T as specified; degenerate scores recorded; no relaxation for infeasible strata | approve as specified |
| CP-2b (final) | Full tier for all three models (the counts allow it) | approve |
| I-1 | **C_fit pooled over both strata** for F̂_j. Revision 2 defines F̂_j on "C_fit" without saying whether it is per stratum; revision 1 said pooled | pooled (100 A + 100 N) |
| I-2 | **Generator use:** a fresh `default_rng(7301)` per model and stratum; parts drawn in the order C_fit → C_cal → V from the remaining pool; A allocated in proportion to the remaining pool | approve |
| I-3 | **A-4 implementation:** exclude any validation flow that matches an X flow on all features that `physical_v1` does not touch. This is stricter than strictly needed, because the E0/G1 lattice candidates are not stored as vectors | approve |
| I-4 | **Unreliable TreeSHAP rows** (additivity gap > 1e-2, v3-A1): they are recorded and counted. The runner does not yet drop S2 for such rows. None has occurred for these models so far (maximum gap 1.1e-5) | stop and report if any occurs |
| I-5 | **Constrained near misses (DD-3):** the G1 candidates are not stored as feature vectors and cannot be rebuilt without re-running the search, so they are **not screened** | omit, and state it as a limitation |
| I-6 | **MLP no_ttl39 D8 candidates:** not screened (they would need a separate MLP no_ttl39 calibration, about 5 min more) | omit; record as not evaluated |
| RUN | Approval to run the three phases (about 1–1.5 h) | — |

## 11. Approved protocol (frozen, Nov 19, 2026, 23:41)

The non-adaptive DEF-2 evaluation was approved under the rules above. It runs in phases with integrity checkpoints, and the evaluation phase requires a separate go-ahead after the draw and calibration have been audited.

| ID | Approved |
|---|---|
| CP-2b | Full tier for all three models, separately for clean attack alerts (A) and false-positive normal alerts (N): C_fit = 100, C_cal = 199, V = 200 in each group |
| CP-3a | α = 0.05, δ_A = δ_N = 0.025; order statistic k = 196 for n = 199; deployed threshold τ = max(τ_A, τ_N); flag only when T(x) > τ |
| CP-3c | The combined LIME-instability and (RF, XGBoost) LIME–TreeSHAP disagreement statistic as specified; empirical-CDF transform and degenerate-score rules unchanged |
| I-1 | The C_fit scores of both groups are pooled to fit the transform; calibration thresholds and false-alarm estimates stay separate per group |
| I-2 | Independent generator streams `default_rng(7301)` per model and group; fixed draw order C_fit → C_cal → V |
| I-3 | The stricter exclusion rule: previously tested flows and vectors matching their `physical_v1` candidate neighbourhood never enter C_fit, C_cal or V |
| I-4 | Stop and report if TreeSHAP fails the numerical reliability rule (additivity gap > 1e-2). The runner raises a stop in this case and computes no fallback |
| I-5 | The G1 near misses are not reconstructed or screened; this is stated as a limitation |
| I-6 | The no_ttl39 MLP candidates are not included; they would need a separate calibration and are outside this evaluation |

**Changes to the runner since the readiness version** (no change to any rule):
- the I-4 stop;
- the runner's SHA-256 is recorded in `parts.json`, `thresholds.json` and `evaluation.json`, and each later phase refuses to run if the runner has changed since the earlier phases;
- the evaluation endpoints listed below;
- timing per screening.

**Evaluation endpoints, fixed before any score on the real pools:**

| Endpoint | Definition | Reporting |
|---|---|---|
| False alarms, normal alerts | flagged / 200 untouched V_N alerts, per model | Wilson and Clopper–Pearson 95% intervals |
| False alarms, attack alerts | flagged / 200 untouched V_A alerts, per model | Wilson and Clopper–Pearson 95% intervals |
| Primary flow-level endpoint (RF) | flows with ≥ 1 unflagged D14-confirmed candidate / 27, compared with 12/27 without the defense | Wilson and Clopper–Pearson 95% intervals |
| Candidate-level interception (RF) | flagged / 132 confirmed candidates | Wilson and Clopper–Pearson; labelled descriptive, because candidates cluster within flows |
| RF D8-only candidates | flagged / 172, a separate group | never counted as successful attacks |
| The 27 original flows | flagged / 27, per model | descriptive |
| Overhead | screenings, seconds and seconds per screening, per model and phase | measured |

**Re-check of the frozen runner:** a second smoke run, `results/v3_prep/def2_smoke/smoke_20261120_054235/` (stand-in data only, 305 s), exercised the I-4 check, the runner-hash checks and the new endpoint fields. The measured time per screening was 1.41–1.46 s (RF), 0.56–0.57 s (XGBoost) and 0.28–0.29 s (MLP).

**Statement fixed in the output:** these are non-adaptive results. They do not establish robustness against an adaptive, threshold-aware attacker, and no candidate is physically valid at packet level.

## 12. Amendment DEF2-A1: encoding eligibility (post-start technical amendment, Nov 20, 2026)

**Why.** The first approved run was started under section 11.
- **Draw:** `results/v3_runs_def2/def2_20261120_055101` passed its audit.
- **Calibration:** failed about 20 minutes later with `ValueError: proto contains a value not seen in training`, raised by the LIME codec before the flow was explained.
- **Cause:** one validation-side normal alert, flow 23252, has protocol `rtp`. This value never occurs on the v3 training side, so the frozen LIME encoder cannot represent the flow and it cannot be screened at all.

  The models themselves accept the flow: their one-hot encoders ignore unknown categories. The flow was in all three normal-alert pools. It was drawn into XGBoost's C_cal and MLP's V.
- **What was lost:** the Random Forest scores computed before the failure, because the runner wrote output only at the end. No `thresholds.json` was written, no evaluation was run, and no score was inspected.

This is a technical incompatibility with the frozen encoder, not an observed defense result. The amendment was approved on Nov 20, 2026 (00:33).

**The first draw was replaced, not preserved as the analysed sample.** It was replaced before any threshold calibration or evaluation was completed. The failed run folder is kept unchanged as a record:
- `parts.json` (SHA-256 `f9dffe56…c6d4`) and `parts.sha256`;
- `failed_calibration/` with the draw and calibration logs, the independent draw audit, and the diagnosis.

The calibration log's "EXIT=0" line was wrong: the shell filled in the exit status when the command started. Later runs record the real Python exit status through a wrapper.

**Read-only scan before the new draw** (`experiments/unsw_v3_def2_encoding_scan.py`, output in `results/v3_prep/def2_encoding_scan/encoding_scan.json`). It covers every row DEF-2 can screen:
- the eligible validation-side pools for each model and group;
- the 27 original flows;
- the 304 G4 primary RF D8 candidates: 132 D14-confirmed and 172 D8-only.

Each row was checked on four things:
- every categorical value (`proto`, `service`, `state`) is a training category of the LIME codec;
- `Codec.encode` succeeds;
- the numeric features are finite;
- the model pipeline predicts.

Separately, the models' fitted one-hot encoders hold exactly the same category sets as the LIME codec for all three models (132 / 13 / 8 values). Result:

| Pool | Before rule | Excluded | After rule | Tier |
|---|---|---|---|---|
| RF, attack alerts | 9,034 | 0 | 9,034 | full |
| RF, normal alerts | 876 | 1 (id 23252, proto `rtp`) | 875 | full |
| XGBoost, attack alerts | 9,012 | 0 | 9,012 | full |
| XGBoost, normal alerts | 793 | 1 (id 23252) | 792 | full |
| MLP, attack alerts | 8,859 | 0 | 8,859 | full |
| MLP, normal alerts | 979 | 1 (id 23252) | 978 | full |

The 27 originals and all 304 G4 candidates are encodable for every model.

**Approved changes:**

| ID | Change |
|---|---|
| A1-1 | **Eligibility rule** (general; no flow is named): a clean alert enters a pool only if the frozen screening pipeline can encode it. Every categorical value must be a training category of the LIME codec, and every numeric feature must be finite. The rule is applied together with the other pool rules (alert, not X, not near-X), before the duplicate-group reduction. Excluded ids, rows and groups are recorded in `parts.json` (`meta.unencodable_excluded`) per model and group. A new audit item, A-9, checks that no drawn id is among them |
| A1-2 | **Checks before scoring:** calibration checks every drawn part (C_fit, C_cal, V) and evaluation checks every set it screens (V, the 27 originals, the G4 candidates). If any row cannot be encoded, the run stops with `EncodingStop` before anything is scored. Nothing is redrawn or substituted automatically |
| A1-3 | **Calibration checkpoints:** one checkpoint per model is written atomically (temporary file, then rename; its SHA-256 written the same way). It holds the C_fit and C_cal scores and timing, with an identity record: model, model SHA-256, runner SHA-256, `parts.json` SHA-256, LIME settings hash, screening seeds, additivity tolerance, and the ordered fit and calibration ids. A resumed run refuses any checkpoint that is partial, does not match its hash, has a different identity, or lacks a score for any id or holds them out of order. The transform and thresholds are always computed from the re-read checkpoint, so an interrupted run that resumes gives the same `thresholds.json` content as an uninterrupted run. Scores are never edited, mixed between runs or used to change the draw |
| A1-4 | **Re-run:** a new draw under the amended runner, with seed 7301 and sizes 100 / 199 / 200 per model and group, followed by calibration under the unchanged CP-3 rules. The first draw is not reused |

**Unchanged:**
- CP-2b, CP-3a, CP-3c, I-1 to I-6 and the evaluation endpoints;
- the models and their hashes;
- the explainer configuration: LIME settings, TreeSHAP background and additivity tolerance;
- the seeds;
- the sampling, transform and threshold rules;
- the official-test guard.

The pools change only by the single excluded flow per normal-alert pool. All strata stay at the full tier.

**Verification before the new draw** (amended runner SHA-256 `34577cb9…`; every exit status recorded by the wrapper; all 0):
- **Unit tests:** `tests/test_v3_def2.py` has 9 tests, all passing. The new ones check:
  - unseen categories and non-finite values are rejected;
  - the pre-flight stops before any scoring;
  - a checkpoint round trip gives identical thresholds;
  - incompatible, tampered, partial and incomplete checkpoints are refused.
- **Fast suite:** 433 passed (6 slow deselected).
- **Encoding scan:** the scan above, re-run with the amended runner. Every remaining pool row is encodable, and each excluded row was confirmed unencodable.
- **Focused real-data smoke test** (`experiments/unsw_v3_def2_unseen_smoke.py`, output `results/v3_prep/def2_encoding_scan/unseen_smoke.json`):
  - the amended pools contain only encodable rows (A 9,034 / 9,012 / 8,859; N 875 / 792 / 978). The excluded ids are recorded: 23252 in each normal-alert pool, nothing else;
  - real rows altered to carry an unseen `proto`, `service` or `state` value, or a non-finite `sbytes` or `dur`, are rejected for all three models, while the unaltered row is accepted;
  - the pre-flight on the failed first draw stops with `EncodingStop` (`xgboost|N:c_cal`, id 23252) and scores 0 rows.
- **End-to-end smoke run** `results/v3_prep/def2_smoke/smoke_20261120_064604/` (stand-in data only, 300 s):
  - calibration now writes per-model checkpoints;
  - its scores and thresholds are identical to those of the pre-amendment smoke run `smoke_20261120_054235`. The amendment does not change the scoring;
  - time per screening: 1.43–1.47 s (RF), 0.55–0.56 s (XGBoost), 0.28 s (MLP).
- **Resume check:** on a copy of that smoke run, `thresholds.json` and the XGBoost checkpoint were deleted and calibration was re-run. RF and MLP resumed from their checkpoints and XGBoost was recomputed. The resulting `models` section (scores, transform, thresholds) is identical to the uninterrupted run's.
