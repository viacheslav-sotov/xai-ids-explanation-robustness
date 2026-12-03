# Proposal P2: TTL and LIME discretization, an intervention test of the rare-bin hypothesis (DISC-1)

**Status:** PROPOSED, not frozen. Nothing has been run apart from the cost benchmark in section 6. After approval, the parameters go into `experiments/disc1_spec_v3.json`. That file, the code, tests and audit are committed before the first DISC-1 explanation.

**Feedback points served (provisional):**
- point 4 (TTL decision, with and without TTL);
- point 10 (explain why attacks did or did not succeed).

## 1. What is known, and why it is only observational

From G4 (`docs/g4_primary_report.md`, RF full42, unconstrained diagnostic):
- all 304 D8 candidates, and therefore all 132 confirmed ones, raise `sttl` from 254 to 255;
- 254 lies in LIME's middle quartile bin (`62 < sttl ≤ 254`, about 65% of training rows);
- 255 lies in the top bin (`sttl > 254`, 11 of 139,520 training rows);
- edits from 62 upward cross into a populated bin and give no D8;
- RF TreeSHAP does not move.

**These are associations among the candidates the search happened to find.** Nothing in G4 changed the explainer, or removed the TTL edit while keeping everything else. The rare-bin account is therefore a supported hypothesis, not a demonstrated mechanism.

**A property of LIME that shapes the design (checked in the code and the benchmark):** with `discretize_continuous=True` and `sample_around_instance=False`, LIME draws its perturbation sample from training bin frequencies. The instance enters only through:
- the bin it falls in;
- its own row as the first sample.

Two vectors in the same bins and explained with the same seed therefore get almost the same explanation. **So whether a change can move LIME at all depends on whether it crosses a bin boundary.**

## 2. Hypotheses (stated before any DISC-1 result)

- **H-cross (necessity of the sttl bin crossing):** the confirmed G4 successes need the `sttl` 254 → 255 crossing. Take it away, either in the explainer (T1) or in the input (U4 below), and the successes disappear.
- **H-rare (rarity, not crossing as such):** the crossing matters because the target bin is almost empty. If the bin boundary is kept but the bin's sampling frequency is made ordinary (T4), the successes also disappear.
- **Alternative to H-rare:** any boundary crossing, rare or not, suffices; in that case T4 keeps the successes.

## 3. Treatments (explainer only; the model, the vectors and all settings except the one named are unchanged)

| ID | LIME discretization of the RF explainer | What differs from T0 |
|---|---|---|
| T0 | Quartile, as in v3 (reference) | — |
| T1 | Quartile, but the `sttl` boundary at 254 is removed (bins `≤ 62`, `> 62`) | **Only `sttl`'s bins**: 254 and 255 share a bin |
| T2 | Decile (LIME built-in) | Every feature's bins change. `sttl`'s top bin is still `> 254`, so it stays rare. Control: is the effect specific to sttl's rare bin? |
| T3 | No discretization (`discretize_continuous=False`) | A different LIME representation; secondary |
| T4 | Quartile bins as T0, but `sttl`'s three bin frequencies set to 1/3 each in the explainer's sampler | **Only the rarity of sttl's top bin**; the crossing is kept |

For T1 and T4, both changes are applied to the standard `LimeTabularExplainer` without changing LIME's code:
- T1: a subclass of LIME's `QuartileDiscretizer`;
- T4: `explainer.feature_frequencies` set after construction.

A test checks that everything except the named item is identical to T0: all other bins, means, standard deviations and frequencies.

**Recalibration:** every treatment computes its own noise band from the 27 original flows at held-out seeds 22/33/44/55, and its own confirmation at seeds 401–404, under that treatment. D8 and D14 are otherwise exactly the G4 definitions (`unsw_targeted_heldout.evaluate_candidates`).

## 4. Units (all frozen, RF full42, unconstrained diagnostic label)

| Unit | Content | Purpose |
|---|---|---|
| U-orig | The 27 G4 flows (originals) | Bands for each treatment |
| U2 | The 304 G4 D8 candidates, including the 132 confirmed (frozen held-out file, hash-checked) | **Primary test set** |
| U4 | The 132 confirmed candidates with `sttl` set back to 254 and every other edit kept, explained under T0 | Input-side ablation of the crossing |
| U1 | The 17 flows with sttl = 254, changed in `sttl` only (254 → 255), explained under T0–T4 | Minimal intervention. Under T1 and T3 the shift is ~0 **by construction** (benchmark: top-10 Jaccard 1.00, ρ 1.00 on 5 probe flows). Reported as a mechanism check, not as evidence |
| U-neg | Every G4 checkpoint-best RF candidate of the 10 flows with sttl = 62 (none reached D8 under T0) | Negative control: should stay null under every treatment |

**Exploratory (labelled as such):** U1 for XGBoost and MLP full42 under T0 and T1, to describe why the same bin crossing does not move their explanations.

## 5. Outcomes and decision rules (fixed now)

- **Primary unit:** the flow. A flow succeeds under a treatment if at least one of its U2 candidates is confirmed (D8 + D14) under that treatment. The T0 reference is the 12 frozen flows; T0 is recomputed and must reproduce them (section 7).
- **H-cross is supported** if both hold:
  - **(a)** flows with confirmed successes fall from T0 to T1, with exact McNemar p < 0.05 over the 27 paired flows;
  - **(b)** in U4, removing the sttl edit leaves at most 2 of the 132 candidates confirmed under T0.

  It is **not supported** if T1 keeps 6 or more of the T0 flows, or if U4 keeps 6 or more flows.
- **H-rare is supported** if both hold:
  - T4 also loses flows against T0 (McNemar p < 0.05);
  - T2 keeps at least half of the T0 flows.

  **The alternative is supported** if T4 keeps 6 or more of the T0 flows. Intermediate outcomes are reported as inconclusive.
- **Secondary measures (descriptive):**
  - candidate-level confirmed counts per treatment;
  - band minima per treatment;
  - `sttl`'s rank and weight in the original vs candidate explanations;
  - U-neg counts.
- **Wording of any result:** it is a causal statement about **this LIME configuration's** response to the explainer intervention, for this RF and these frozen candidates. It is not a statement about the RF's decision function (RF probabilities are identical under all treatments) or about TTL in other datasets.

## 6. Cost (benchmark, Nov 24, single process, RF full42)

**Seconds per LIME call:**

| T0 | T1 | T2 | T3 |
|---|---|---|---|
| 0.225 | 0.224 | 0.234 | 0.188 |

- Explainer build: 0.1–1.0 s.
- T4 has the same cost as T0.

**LIME calls:**
- **per treatment:**
  - originals: 27 × 8 seeds;
  - candidates: about 470 vectors × 4 held-out seeds;
  - confirmation: 4 seeds per D8 vector;
  - about 3,500 calls, or 13–14 min single process.
- **total:** 5 treatments plus U4 plus the exploratory XGB/MLP part, about 20,000 calls.

**Time:**
- about **75 min** single process;
- about **25 min wall** with one process per treatment (4–5 processes);
- audit about 15 min.

## 7. Integrity

- **T0 reproduction gate:** before any other treatment runs, T0 recomputes the frozen G4 held-out metrics for the 27 originals and all 304 U2 candidates. They must be identical to the stored values, else stop.
- **Inputs:** frozen G4 files are hash-checked and read-only. Outputs go to the new folder `results/v3_runs_disc1/`.
- **Independent audit:**
  - recomputes bands, D8/D14 flags and the McNemar tables from cached weights;
  - re-explains 100 random cached entries (bit-identical);
  - checks that each treatment differs from T0 only in the named item.
- **Tests:**
  - T1 bins and T4 frequencies;
  - all other discretizer statistics identical to T0;
  - the seeds are G4's held-out and confirmation seeds (22/33/44/55, 401–404), on purpose, so that T0 reproduces G4 exactly.
- **Isolation:** the official test file is not used, and everything runs under the guard.
