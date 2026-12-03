# DISC-1: does the G4 Random Forest LIME change need the rare `sttl` bin? Results

**Date:** Nov 24, 2026.

| Item | Value |
|---|---|
| Spec | `experiments/disc1_spec_v3.json` (disc1-v3-1), frozen at commit `94daa82` before any DISC-1 explanation |
| Run | `results/v3_runs_disc1/disc1_20261124_210015/` |
| Code | `experiments/unsw_disc1.py` |
| Independent audit | `experiments/unsw_disc1_audit.py` (fix `83a7f9e` made before the run) |
| Tests | `tests/test_disc1.py`, 7 passed |

**Label:** an **explainer intervention** on **unconstrained diagnostic** candidates (G4 policy).
- The model, its predictions, every input vector and every seed are fixed. Only LIME's discretization changes.
- No candidate is a realizable network attack.
- The results describe how *this* LIME configuration responds for *this* Random Forest (full42) and *these* frozen G4 candidates.

## 1. Design (as frozen)

**Treatments:**

| ID | Treatment |
|---|---|
| T0 | v3 quartile LIME (control) |
| T1 | `sttl`'s 254 boundary removed, so 254 and 255 share a bin; nothing else changed |
| T2 | Decile bins for every feature; `sttl` keeps a rare top bin `> 254` |
| T3 | No discretization |
| T4 | Quartile bins kept, but `sttl`'s three bins sampled with frequency 1/3 each; the crossing is kept, the rarity removed |

Tests and the audit check that T1 and T4 differ from T0 only in the named item. Both passed.

**Units:**
- **Primary:** all **1,317** unique G4 RF checkpoint-best candidates on 27 flows. They were not selected on any explanation outcome.
- **Labelled extras:**
  - an outcome-selected **diagnostic** (U4);
  - a mechanism check (U1);
  - an exploratory XGBoost/MLP check.

**Criteria:**
- G4's D8 (held-out seeds 22–55) and D14 (401–404).
- The noise band is **recalibrated under each treatment** from the originals' own explanations under that treatment.
- A flow succeeds if any of its candidates is confirmed.

**Pre-registered decision rule:** exact McNemar over the 27 flows, against T0.
- **Supported:** p < 0.05, the treatment keeps at most ¼ of T0's flows, and it adds at most 1 new flow.
- **Not supported:** it keeps at least ¾ of T0's flows, or it has at least as many flows as T0.
- **Otherwise:** inconclusive.

**Pre-freeze changes (made before any result, recorded in the spec):**
- the primary set was changed from the 304 outcome-selected D8 candidates to all 1,317 candidates;
- an inconsistency between the McNemar and flow-count thresholds in the proposal was removed.

## 2. T0 reproduction gate: passed

T0 recomputed the frozen G4 held-out results for all 1,317 candidates **exactly**:
- identical D8 (304), confirmation and confirmed (132) flags;
- maximum absolute difference in the held-out means and band minima: **0.0**;
- the same 12 flows.

## 3. Primary result

| Treatment | Candidates D8 | Confirmed | Flows with a confirmed change (of 27) | Wilson 95% | Held-out band, median of per-flow J10 minimum |
|---|---:|---:|---:|---|---:|
| **T0** quartile (control) | 304 | 132 | **12** | 27.6–62.7% | 0.818 |
| **T1** sttl 254/255 merged | **0** | **0** | **0** | 0–12.5% | 0.818 |
| T2 decile | 1 | 0 | 0 | 0–12.5% | 0.667 |
| T3 continuous | 17 | 16 | 3 | 3.9–28.1% | 0.818 |
| T4 sttl frequencies 1/3 | 42 | 27 | 5 | 8.2–36.7% | 0.667 |

**Pre-registered verdicts** (all T0 flows were lost under every treatment):

| Comparison | Lost (b) | New (c) | Kept | Exact McNemar p | Verdict |
|---|---:|---:|---:|---:|---|
| **H-cross: T1 vs T0** | 12 | 0 | 0 | 0.00049 | **supported** |
| H-rare: T4 vs T0 | 12 | 5 | 0 | 0.143 | **inconclusive** (5 new flows > 1) |
| T2 vs T0 (descriptive) | 12 | 0 | 0 | 0.00049 | (rule: supported) |
| T3 vs T0 (descriptive) | 12 | 3 | 0 | 0.035 | (rule: inconclusive) |

**Reading:**
1. **H-cross is supported.** Removing *only* `sttl`'s 254/255 boundary from the explainer removes every one of the 132 confirmed changes and all 12 flows. Nothing new appears (0 D8 among 1,317 candidates). The band is unchanged (median 0.818).
   - For this RF and these candidates, the confirmed LIME changes **require** the `sttl` bin crossing.
   - This is now an interventional result. The G4 evidence was only an association.
2. **The input-side diagnostic agrees** (outcome-selected, not part of the decision rule). U4 sets `sttl` back to 254 in the 132 confirmed candidates and keeps every other edit; all stay detected. **0 of 132** reach D8 under T0.
3. **H-rare is not established by the pre-registered rule.**
   - T4 keeps the crossing but makes `sttl`'s top bin as frequent as the others. It **loses all 12 T0 flows** (0 confirmed candidates with the 254 → 255 edit).
   - But it **creates 5 new flows** (27 confirmed candidates), so the frozen rule returns *inconclusive*.
   - **Observed, not tested:** every one of those 27 candidates raises `sttl` from 62 to 67–89, into the middle bin. Under T4 that bin is sampled at 1/3 instead of its training share (about 65%). Its 10 flows had produced no D8 under T0.
   - This pattern is consistent with LIME being sensitive to how rare the *target* bin is. It was **not predeclared** and is labelled exploratory.
4. **T2 is not a clean control.**
   - Decile bins keep `sttl`'s rare top bin, yet T2 has no confirmed changes.
   - Decile LIME is noisier: the median band minimum falls from 0.818 to 0.667, so a change must be larger to count.
   - So T2 shows that the T0 successes are specific to the quartile configuration. It cannot separate rarity from noise level.
5. **T3** (no discretization) loses all 12 T0 flows and confirms changes on 3 other flows. 11 of its 16 confirmed candidates edit `sttl` (10 to values other than 255). Descriptive only.

## 4. Mechanism check and exploratory parts

**U1: `sttl` 254 → 255 alone, 17 flows.** All are still detected.

| Treatment | D8 | Confirmed |
|---|---:|---:|
| T0 | 12 | 2 |
| T1–T4 | 0 | 0 |

Under T1 and T3 this is expected by construction: LIME sees the change only through bin membership. Under T4 the crossing is kept but the target bin is ordinary, and the change also disappears.

**Exploratory U1 for XGBoost and MLP full42** (their own LIME, T0 and T1): 0 D8 under both. The same bin crossing does not move their explanations, matching G4.

**Rank of `sttl`:** median rank 1 in the held-out explanations of the 27 originals and of the 132 T0-confirmed candidates, under every treatment (descriptive). `sttl` is already the top-ranked feature. The changes concern the **rest** of the ranking, consistent with D8 measuring the top-10 set and the Spearman ranking.

## 5. Independent audit: passed (`audit.json`, `audit_ok: true`)

| Check | Result |
|---|---|
| Inputs | Spec, code, model, frozen G4 file and source hashes equal |
| Treatment invariants | Rebuilt with the audit's own code: T1 changes only `sttl`'s bins; T4 only `sttl`'s frequencies; T2's top `sttl` bin is `> 254`; T3 has no discretizer |
| Recomputation | Bands, shifts, D8, D14 and flow sets recomputed from the cached weights with separate metric code: 0 row mismatches in all 5 treatments × 1,317 candidates |
| T0 gate | Re-checked against the frozen G4 file: passed |
| Decisions | McNemar and verdicts recomputed: equal to the analysis |
| Re-explanation | 100 random cached entries: 100/100 bit-identical |

## 6. Cost and run notes

| Item | Value |
|---|---|
| LIME calls | 36,767 in total (T0 9,063; T1 7,110; T2 6,778; T3 6,850; T4 6,966) |
| Time per call | 0.25–0.37 s with 3 processes in parallel |
| Wall time | About 85 min in total: T0, T1, T4 in parallel, then T2, T3 |

**Run notes:**
- The official test partition was not used.
- RF hash was checked after the run.
- One fix was made to the audit before the main run: it now explains originals at confirmation seeds only when needed, as the runner does (commit `83a7f9e`). The fix was found in the smoke run; the smoke audit then passed.

## 7. What this does and does not show

**What it shows (conditional on the settings above):**
- The 132 confirmed G4 Random Forest LIME changes depend on the `sttl` 254 → 255 crossing of a LIME quartile-bin boundary. Removing that one boundary, or removing the TTL edit from the inputs, eliminates them all.
- The RF's own prediction and TreeSHAP attribution are unaffected by the explainer change, by construction.

**What it does not show:**
- whether rarity *alone* is the cause (H-rare is inconclusive by the pre-registered rule);
- anything about XGBoost/MLP beyond the 17-flow exploratory check;
- anything about other datasets or LIME settings;
- anything about whether a sender can make a sensor observe TTL 255 (no physical claim).

**Practical implication for the paper (to be worded in v4 only after review):** the only unconstrained explanation changes we found are a property of the LIME discretizer's treatment of a near-empty bin. Merging that bin removes them at no detection cost.
