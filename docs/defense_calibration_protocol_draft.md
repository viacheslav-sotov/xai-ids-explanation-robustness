# DEF-1/DEF-2 calibration and splitting protocol: draft to resolve DD-1, DD-5 and DD-6

**Status:** PROPOSED, Nov 19, 2026. Not approved, implemented or run. It refines `docs/defense_protocols_draft.md`.

**Update (Nov 19, after review):**
- CP-1 and CP-4 are approved.
- CP-2 is approved conditionally, pending a feasibility audit.
- CP-3 is on hold.

Sections 2 and 3 are superseded by `docs/defense_calibration_cp2_cp3_rev.md`. The claim in section 3 that the empirical-tail rule controls the future false-alarm rate is withdrawn.

**Already decided:**
- tentatively approved: DD-1;
- approved: DD-2, DD-3, DD-4, DD-7, DD-8, DD-10 (benchmark proposal only);
- deferred: DD-9.

**This draft asks for approval of:** DD-5 and DD-6, the exact DD-1 seed sets, and the identity/overlap audit.

## 1. DD-1: exact seed sets and explanation calls for DEF-1

**Seed sets.** All are fixed now and disjoint from every seed already in use. Seeds in use:
- LIME: 11, 22, 33, 44, 55 (search and held-out), 66 and 77 (planned G2), 401–404 (D14);
- DEF-1 display: 301–305;
- DEF-2 screening: 501–504 (proposed);
- KernelSHAP: 601–604 (proposed, KS-1).

| Role | Seed groups (5 seeds each) |
|---|---|
| Defended explanation shown to the analyst and queried by the attacker | D = {301, 302, 303, 304, 305} |
| Held-out band and shift (mirrors D8's 4 seeds and 6 pairs) | B1 = {311–315}, B2 = {321–325}, B3 = {331–335}, B4 = {341–345} |
| Confirmation (mirrors D14) | C1 = {411–415}, C2 = {421–425}, C3 = {431–435}, C4 = {441–445} |

**Definitions:**
- **Ē_G(x)** is the mean LIME weight vector over the 5 seeds of group G.
- **Band:** the minimum top-10 Jaccard and the minimum Spearman ρ over the 6 pairs of {Ē_B1(x), …, Ē_B4(x)}.
- **Shift:** the mean over k = 1–4 of J and ρ between Ē_Bk(x) and Ē_Bk(x′).
- **Defended D8:** both means fall below the band minima.
- **Defended D14:** the same test with C1–C4, with its own band.

**Explanation calls:**

| Item | LIME calls |
|---|---|
| Original flow: D display | 5 |
| Original flow: band B1–B4 | 20 |
| Original flow: confirmation band C1–C4 | 20 |
| Candidate: shift on B1–B4 | 20 |
| Candidate: confirmation on C1–C4 (only if the defended D8 is met) | 20 |
| Adaptive attacker per Ē_D query, primary accounting (DD-2) | 5 charged |
| Adaptive attacker per Ē_D query, free-averaging sensitivity | 1 charged, 5 computed |

**Scale examples:**
- **Re-scoring the existing G4 RF full42 candidates** (1,317 candidates, 27 flows): 27 × 45 + 1,317 × 20 + (D8-met candidates) × 20 ≈ 27,600 + 20 per defended-D8 candidate. That is about 2.5–3 h at the G4 RF rate (about 3 LIME calls/s); to be confirmed by the DD-10 benchmark.
- **An adaptive DEF-1 attacker with a 100-call budget** gets 20 Ē_D queries (primary accounting) or 100 Ē_D queries (sensitivity run).

## 2. DD-5: calibration and evaluation partitions (identity and overlap audit)

**Population (DD-7):** clean, unmodified flows that produce an attack alert (P(Attack) ≥ 0.5) for the model being screened. These are true-positive attacks plus false-positive normal flows. Flows that the model predicts Normal produce no alert and are reported separately for completeness only.

**Source:** the v3 **validation side** of the duplicate-disjoint split (34,881 rows, digest `1d4c347d…`). It is read through the guarded loader, which never opens the official test file.

**Exclusion set X** (fixed and hashed before drawing):
1. the 263-flow frozen attack sample (which contains the 27-flow subsample);
2. the 10 excluded v2 pilot official ids;
3. official flow 74771 (transfer check; also a pilot id);
4. any flow whose 42-feature vector hash equals that of a flow in items 1–3. The validation side can contain within-partition duplicates, so this is checked by vector hash, not only by id;
5. any flow used to tune or develop a defense before the evaluation. **None exists now.** Any later use must be recorded in the manifest before the evaluation draw.

**Draw** (per screened model; RF, XGBoost and MLP full42 separately):
1. Pool P = (validation-side alert-producing flows) minus X.
2. Group P by 42-feature vector hash, so identical vectors stay together.
3. Stratified group draw with `default_rng(7301)`, a new seed unused elsewhere, giving two **disjoint** parts:
   - **calibration part C:** 150 true-positive attack flows (stratified by `attack_cat`, at most proportional, shortfalls recorded) + 150 false-positive normal flows (or all available, if fewer);
   - **evaluation part V:** the same composition, drawn from P minus C.
4. If fewer than 150 false positives exist for a model, that is recorded and FP flows are split 50/50. No other model's flows are substituted.

**Identity and overlap audit** (an automated test; all must pass, and the manifest is hashed before any score is computed):

| Check | Rule |
|---|---|
| A-1 | C ∩ V = ∅ by official id **and** by vector hash |
| A-2 | (C ∪ V) ∩ X = ∅ by official id and by vector hash |
| A-3 | C ∪ V ⊂ validation-side ids; ∩ training-side ids = ∅; no vector hash shared with the training side (guaranteed by the split, re-checked) |
| A-4 | No candidate row from E0, G1, G4 or the transfer check (modified flows) appears in C or V (by vector hash) |
| A-5 | The official test file is never opened (guard active; `official_test_used: false` in the run status) |
| A-6 | Every C and V flow is still an attack alert under its pinned model (prediction recomputed) |
| A-7 | Category and flow-type composition of C and V reported; shortfalls listed |
| A-8 | Manifest of ids, vector hashes, model hashes, seeds and the code hash, committed before scoring |

## 3. DD-6: threshold calibration with an exact family-level correction

**Screening scores** for an alert x, computed with screening seeds S = {501, 502, 503, 504}:
- **S1a** = 1 − mean pairwise top-10 Jaccard of LIME over S (6 pairs);
- **S1b** = 1 − mean pairwise Spearman ρ over S;
- **S2a** = 1 − top-10 Jaccard(TreeSHAP(x), mean LIME over S) (RF and XGBoost only);
- **S2b** = 1 − Spearman ρ(TreeSHAP(x), mean LIME over S) (RF and XGBoost only).

The scores are oriented so that a higher value means more suspicious. The MLP uses the S1 family only. S3 (rare bin) is a secondary, post-hoc rule (DD-4) with its own separately reported threshold. It is excluded from the primary family.

**Family-level calibration (per model, on C only).** The rule uses the max of empirical tail probabilities.
1. For each score j and each x ∈ C, compute the empirical upper-tail rank p_j(x) = (1 + #{c ∈ C : s_j(c) ≥ s_j(x)}) / (|C| + 1).
2. The family statistic is m(x) = min_j p_j(x).
3. The threshold τ is the largest value such that the fraction of x ∈ C with m(x) < τ is at most α. With α = 0.05 this is the empirical 5th percentile of m over C.
4. A new alert x is flagged if min_j p_j(x) < τ, where p_j(x) is computed against the stored calibration scores.

This controls the **family-wise** false-alarm rate (any score firing) at about α on C, without the conservativeness of Bonferroni.

**Sensitivity rows** (reported, not primary): Bonferroni, where each score is flagged above its own (1 − α/k) quantile; α = 0.01.

**Estimation on V only:**
- the false-alarm rate on V, with Wilson 95% intervals, overall and by category and flow type;
- V is never used for thresholds.

**Detection** (DD-3, interpretations kept separate):
- the fraction of manipulated explanations flagged, at the flow and candidate level, for:
  - G4 diagnostic D8+D14 candidates;
  - G4 D8-only candidates;
  - G1 constrained near misses (the closest 20 per model), which are not manipulations by our criterion;
  - G2 adaptive cases (later).

**Adaptive attacker (DD-8):** knows τ and the calibration scores. A candidate is accepted only if it is unflagged. Each screening evaluation is charged 4 LIME calls plus 1 TreeSHAP call against the 100-call budget.

**Locked before any score is computed:** α, the score family, the tie rule (≥ in the ranks) and the per-model calibration. Thresholds are frozen and hashed after calibration, before V or any manipulated candidate is scored.

## 4. DD-10: lightweight benchmark first

**Measurements:** about 30 alerts per model, without results interpretation:
- wall time per LIME call;
- per Ē_G (5 calls);
- per DEF-2 screening (4 LIME + 1 TreeSHAP);
- peak RAM, single process.

**Rule:** benchmark output is timing only, never scores or flags. It runs only after G4 secondary has finished and after approval.

## Decisions requested

| ID | Decision |
|---|---|
| CP-1 | Approve the DD-1 seed groups and call accounting above |
| CP-2 | Approve DD-5 as specified: per-model populations, exclusion set X, `default_rng(7301)`, 150 + 150 per part, audit A-1…A-8 |
| CP-3 | Approve DD-6: the max-of-empirical-tail family rule, α = 0.05 primary; Bonferroni and α = 0.01 as sensitivity rows |
| CP-4 | Approve the DD-10 benchmark (timing only), to run after G4 secondary |
