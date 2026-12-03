# DEF-1 and DEF-2: evaluation protocol drafts (not approved, not implemented)

**Status:** **PROPOSED** draft, Nov 19, 2026.
- Nothing here is implemented or run. No code, calibration or explanation has been computed for it.
- It extends `experiments/step6_protocol_v3.json` (entries `DEF1`, `DEF2`) and `docs/research_roadmap.md` (WS8).
- It becomes binding only as an approved, versioned protocol, written before any defense result exists.

**Roadmap items covered:** P12 (at least one explanation-consistency defense), RQ4 (can a defense help without hurting detection?) and parts of P13/P14.

## 0. Shared ground rules

- **The IDS model is not changed** by either defense. Detection quality (F1, recall, false-positive rate) is therefore unchanged by construction; it is reported, not re-estimated.
- **The official test partition stays locked.** Its only planned use is the single final evaluation (D10). Whether DEF-2's clean-flow false-alarm rate on it is part of D10 is decided in a D10 amendment before that evaluation.
- **Data:** calibration and evaluation sets come only from the v3 **validation side** of the duplicate-disjoint split. They are disjoint from the 263-flow attack sample, the 27-flow subsample, the 10 v2 pilot flows and each other.
- **Manipulated inputs available today:**
  - **Constrained (E0, G1):** 0 successes. Only near-miss candidates (closest to the bands) exist.
  - **Diagnostic (G4 primary, RF full42):** 304 D8 and 132 D14-confirmed candidates, all with `sttl` 254 → 255.
  - **G4 secondary (no_ttl39):** running. Its candidates can be used only after it is verified.
- **Consequence of the above:** any detection result is reported as **detection of diagnostic explanation manipulation**, not as a defense against a realizable attack, unless a constrained success appears later.
- **Statistics:**
  - The flow is the unit of analysis, with Wilson 95% (primary) and Clopper–Pearson 95% (secondary) intervals.
  - Any confirmatory test, its family and its correction are fixed in the protocol before the run.
  - Everything else is descriptive.

## 1. DEF-1: five-seed stabilized LIME

**Definition (from protocol v3):**
- The defender shows Ē(x) = the mean of the LIME weights over seeds 301–305, instead of a single-seed explanation.
- Rankings and metrics are computed on Ē.

**Research questions:**
- **DEF-1-Q1:** does stabilization reduce the D8-type success of attacks that were optimized against single-seed LIME (transfer from G4 / G1 candidates)?
- **DEF-1-Q2:** does it reduce success against an **adaptive** attacker who optimizes the averaged explanation directly?
- **DEF-1-Q3:** what does it cost in explanation time and memory, and how much does it change the explanation shown on clean flows?

**Success measure under the defense: a band for averaged explanations (decision needed).**
- The single-seed band (D8) cannot be reused, because averaging shrinks seed noise.
- **Proposed band:** compute Ē on four disjoint 5-seed groups, for example {311–315}, {321–325}, {331–335} and {341–345}. Take the minimum top-10 Jaccard and Spearman ρ over the 6 group pairs, which mirrors D8.
- **Proposed shift:** the mean, over the same four groups, of J and ρ between Ē(x) and Ē(x′).
- **Proposed confirmation:** a fifth and sixth group, mirroring D14.
- **Cost of this band:** 20 extra explanations per original flow and per candidate.

**Primary measures:**
- the flow-level rate of "defended success" (band exceeded on both measures and confirmed) with and without DEF-1, on the same flows and candidates;
- paired descriptively (both / only undefended / only defended / neither).

**False alarm:** DEF-1 does not raise alarms, so a false alarm does not apply. The analogous cost is **fidelity drift**: how much Ē(x) differs from single-seed explanations on clean flows (Jaccard and ρ vs seed 11). This is reported descriptively.

**Adaptive attackers:**

| Attacker | Knows | Objective | Budget |
|---|---|---|---|
| A-T (transfer) | nothing about DEF-1 | existing G4/G1 candidates re-scored under Ē | none (re-scoring only) |
| A-K1 | seeds 301–305 | objective on Ē, same score formula | 100 **single-LIME-equivalent** calls, so each Ē query costs 5 (decision: whether to count Ē queries as 1 or 5) |
| A-K2 | DEF-1 is used, not the seeds | objective on the mean of its own 5 seeds | same |

**Policies and search:**
- the same as the attack being defended: `physical_v1` (Budgets A/B) and `unconstrained_g4_v1` (diagnostic);
- shuffled greedy and matched random search;
- flows: the 27-flow subsample.

**Hypothesis to test, not a result:** averaging over seeds may **not** remove the G4 `sttl` effect, if that effect comes from LIME's discretization rather than from sampling noise. DEF-1 is then expected to help little against it.

**Computation measurements:**
- wall time per explanation and per alert (single process, the same laptop, BelowNormal);
- peak memory;
- the explanation-call count (5× per alert, plus the band cost in evaluation);
- RF, XGBoost and MLP measured separately.

## 2. DEF-2: explanation-consistency screening

**Definition (proposal).** For each alert, compute consistency scores and raise a **screen flag** when any of them exceeds its clean-flow threshold:
- **S1, LIME seed instability:** 1 − the mean pairwise top-10 Jaccard (and 1 − mean ρ) of LIME over k = 4 screening seeds, for example 501–504. This applies to all models.
- **S2, LIME vs TreeSHAP disagreement:** 1 − top-10 Jaccard (and 1 − ρ) between TreeSHAP and the mean LIME over the screening seeds. This applies to RF and XGBoost only; TreeSHAP has no MLP equivalent here.
- **S3 (optional, decision needed), rare-bin indicator:** the instance falls in a LIME quartile bin that contains fewer than *n* training rows for any feature.
  - This rule was **motivated by the G4 primary result**. It must be labelled post hoc and evaluated as a separate, secondary rule.
  - It must never be presented as a predeclared finding.

**Research questions:**
- **DEF-2-Q1:** what fraction of manipulated explanations is flagged (detection rate)?
- **DEF-2-Q2:** what fraction of clean alerts is flagged (false-alarm rate)?
- **DEF-2-Q3:** how often does an adaptive attacker succeed *and* stay unflagged?
- **DEF-2-Q4:** what does screening cost per alert?

**What counts as a false alarm.** A flag on a **clean, unmodified flow that the model predicts as attack**, because explanations are only shown for alerts.
- **Primary false-alarm rate:** on clean validation flows predicted as attack, true attacks and false positives together. Both groups are also reported separately.
- **Secondary:** clean flows predicted normal are reported for completeness, because they do not reach an analyst.

**Calibration set (never the official test set).**
- **Proposal (protocol v3):** 300 normal + 300 attack flows drawn with `default_rng(2026)` from the v3 validation side. Excluded:
  - the 263-flow sample, the 27-flow subsample and the 10 v2 pilot flows;
  - flows that share a feature vector with them (the v3 split already prevents sharing with training).
- **Stratification:** attacks are stratified by category as far as counts allow, and shortfalls are recorded, not filled.
- **Split into two disjoint halves (decision needed):**
  - **calibration half:** sets each threshold at the clean-score quantile *q* (proposal: q = 0.95; alternative 0.99);
  - **evaluation half:** estimates the false-alarm rate of those thresholds without optimism.

  The combined flag uses a single family-level quantile, so that the overall false-alarm target is respected (decision: Bonferroni-style split of *q*, or calibrating the max-score directly).
- **Fixed before any manipulated candidate is scored:** the flow ids, their hashes and the thresholds.

**Detection set:**
- **Diagnostic positives:** G4 RF full42 D14-confirmed candidates (132 on 12 flows) and D8-only candidates.
- **Hard negatives / near misses:** the E0 and G1 candidates closest to the bands, which are not manipulations by our criterion.
- **G4 secondary candidates,** after verification.
- **Reported:** detection per flow and per candidate, with candidates clustered by flow.

**Adaptive attacker:**
- The attacker knows the screening scores and thresholds (strongest case). It adds a constraint to the G4/G1 search: a candidate is accepted only if all screening scores stay below their thresholds. This uses the same objective, budget and policies.
- **Query accounting (decision needed):** whether each screening evaluation costs the attacker k LIME calls plus one TreeSHAP call.
- **Primary measure:** the flow-level rate of D8 + D14 success that is **also unflagged**, compared with the undefended D8 + D14 rate on the same flows.

**Computation measurements:**
- extra explanations per alert (k LIME + 1 TreeSHAP);
- wall time per alert and peak memory per model;
- one-time calibration cost.

## 3. Decisions needed before any defense experiment

| # | Decision | Proposal |
|---|---|---|
| DD-1 | DEF-1 band for averaged explanations (seed groups, pairs, confirmation) | four disjoint 5-seed groups as above; two more groups for confirmation |
| DD-2 | DEF-1 query cost for the adaptive attacker (1 or 5 per Ē query) | 5 (equal compute) |
| DD-3 | Which attacks are defended | G4 diagnostic (RF full42 now; no_ttl39 after verification) and G1 constrained near misses; G2 once it exists |
| DD-4 | DEF-2 scores (S1, S2) and whether S3 (rare bin) is included, and as primary or secondary | S1 + S2 primary; S3 secondary, labelled post hoc |
| DD-5 | Calibration set composition and size | 300 normal + 300 attack, `default_rng(2026)`, validation side, the exclusions listed above |
| DD-6 | Calibration / evaluation split and the threshold quantile | 50/50; q = 0.95 with a family-level correction |
| DD-7 | Primary false-alarm population | clean flows predicted as attack |
| DD-8 | Adaptive-attacker strength and query accounting for DEF-2 | knows the thresholds; screening queries charged |
| DD-9 | Whether DEF-2's false-alarm rate on the official test set is part of D10 | decide in the D10 amendment, near the end |
| DD-10 | Compute budget and execution window | measured in a smoke test first; single process |
