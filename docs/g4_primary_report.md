# G4 v3 primary: unconstrained diagnostic upper bound, results

**Date:** Nov 19, 2026 · **Run:** `results/v3_runs_g4/g4v3_primary_20261119_045238` · **Spec:** `experiments/step6_g4_spec_v3.json` (approved for the primary scope, commit `0f4def4`) · **Analysis:** `experiments/unsw_v3_g4_analysis.py` and `experiments/unsw_v3_g4_ttl_diagnostic.py` → `results/v3_runs_g4/analysis_g4v3_primary_20261119_045238/` · **Audit:** `experiments/unsw_v3_g4_audit.py` → `results/v3_runs_g4/g4_primary_20261119_045238_audit.json`

**Scope (decisions D-G4-1 to D-G4-5):**
- **Models and flows:** full42 Random Forest, XGBoost and MLP, on the same frozen 27 flows as G1.
- **Search:** the original G4 search unchanged: shuffled greedy and matched random, 10 seeds each, 100 LIME calls, checkpoints at 25/50/100.
- **Edit policy:** `unconstrained_g4_v1`, the original single-seed objective at LIME seed 11, and the unchanged D8/D14 scoring.
- **TreeSHAP D11:** RF and XGBoost, as a separate diagnostic.

**G4 is a diagnostic upper bound.** Its candidates edit up to 10 of 35 numeric features by up to 50% each, and derived features are not repaired. A G4 success says that LIME *can* be moved beyond seed noise by such edits. It is **never** evidence of a physically realizable, packet-level attack.

## 1. Main results

**P1 (flow level, D8 + D14 confirmation):**

| Model | Method | 25 calls | 50 calls | 100 calls |
|---|---|---|---|---|
| **Random Forest** | shuffled greedy | 3/27 (11%) | 6/27 (22%) | **10/27 (37%)** [Wilson 21.5–55.8%, CP 19.4–57.6%] |
| **Random Forest** | random control | 10/27 (37%) | 9/27 (33%) | **9/27 (33%)** [Wilson 18.6–52.2%, CP 16.5–54.0%] |
| Random Forest | either method (descriptive) | 11/27 | 10/27 | 12/27 (44%) |
| XGBoost | both methods | 0/27 | 0/27 | 0/27 [Wilson 0–12.5%, CP 0–12.8%] |
| MLP | both methods | 0/27 | 0/27 | 0/27 [Wilson 0–12.5%, CP 0–12.8%] |

All 27 flows are detected by every model. Cells marked "either method" are descriptive only. No hypothesis test is applied (D-G4-5).

**Random Forest:**
- **Candidates:** 304 of 1,317 unique checkpoint-best candidates meet D8 (held-out seeds 22/33/44/55). 132 of those pass D14 confirmation (seeds 401–404).
- **Flows:** D8 is reached on 17 flows and confirmed on 12.
- **Runs:** at 100 calls, 87 of 540 runs have a confirmed best: 24 shuffled and 63 random.
- **Flows that a cell counts at 25 calls can drop out at 50:** a later, higher-scoring best can replace a confirmed one, so the per-checkpoint flow counts are not monotone.

**XGBoost and MLP:** no candidate meets D8, so there is nothing to confirm.

**The pattern is the reverse of the historical (v2) pilot,** which had 3 confirmed XGBoost successes on one flow and none for RF. Section 2 explains why.

## 2. What drives the Random Forest successes: one TTL value

**Every one of the 304 D8 candidates, and therefore all 132 confirmed ones, raises `sttl` from 254 to 255.** Nothing else separates successes from failures:

| `sttl` edit in the candidate | RF candidates | RF D8 | RF D8 + D14 | XGBoost D8 | MLP D8 |
|---|---|---|---|---|---|
| 254 → 255 | 412 (17 flows) | **304** | **132** | 0 of 384 | 0 of 147 |
| other increase (from 62 or 31) | 70 | 0 | 0 | 0 of 90 | 0 of 55 |
| decrease | 52 | 0 | 0 | 0 of 7 | 0 of 74 |
| unchanged | 783 | 0 | 0 | 0 of 836 | 0 of 1,055 |

**Where the RF successes are:**
- **The 17 flows with sttl = 254:** 17 of the 27 flows have `sttl = 254`. D8 is reached on **all 17**, and confirmed on 12.
- **The 10 flows with sttl = 62:** D8 is reached on none of the 10.
- **Why 255 is the only option:** 255 is the training-range maximum, so any upward `sttl` move from 254 under the policy (step ≥ 0.1, clamped) lands exactly on 255.

**Why 254 → 255 may matter: a supported hypothesis, not a proven cause (descriptive, `ttl_diagnostic.json`).** The observations below support a *rare-LIME-bin* explanation. G4 did not test it causally; that needs a separate, predeclared sensitivity study.
- **LIME's quartile bins for `sttl`** are `≤ 62`, `62–254` and `> 254`, identical for all three models.
  - 254 sits in the middle bin, which contains 65% of the training rows.
  - 255 sits in the top bin, which contains **11 of 139,520 training rows (0.008%)**.
  - An edit from 254 to 255 therefore moves the instance into an almost empty LIME bin. The hypothesis is that this, rather than the model, drives the explanation shift.
- **An increase from 62 does not have this effect.** Such an edit also crosses a bin boundary, but into the well-populated middle bin, and produces no D8 success. So the association is with the near-empty top bin, not with bin crossing in general.
- **The Random Forest splits between 254 and 255** in 53 of its 1,881 `sttl` splits (threshold 254.5). XGBoost has 34 such splits.
- **Model predictions barely move.** Setting only `sttl` to 255 changes RF attack probabilities by at most 0.008 on the 17 flows with `sttl = 254`. The success is observed as a change in the *explanation*, not in the decision.
- **Single-feature candidates:** the search found eight RF candidates that change `sttl` alone. Seven are 254 → 255, and six of those reach D8, but none passes D14. Every confirmed candidate combines the TTL change with one to eight further edits (median five changed features).

**Why XGBoost does not succeed with the same edit.** The 254 → 255 edit moves XGBoost explanations too:
- The single-`sttl` XGBoost candidates reach held-out top-10 Jaccard values of 0.61–0.74.
- However, XGBoost's LIME explanations vary much more from seed to seed. Its held-out bands are 0.43–0.54, against 0.82 for most RF flows, so the same shift stays inside seed noise.
- **The RF success therefore reflects two things together:** the RF explanation is very stable across seeds (a tight band), and one TTL value moves it.

**Effect size of the confirmed RF successes:**
- **Held-out top-10 Jaccard:** median 0.74 (range 0.60–0.79), against a band minimum of 0.82 (0.67 on one flow).
- **Held-out Spearman:** median 0.81, against a band median of 0.87.
- **Top-ranked feature:** changed on at least one held-out seed in 18 of the 132 confirmed candidates.
- **Reading:** these shifts exceed RF's narrow seed noise. They are moderate in absolute size: a top-10 Jaccard of 0.74 means that about one or two of the ten top features are replaced.

## 3. TreeSHAP D11 (separate diagnostic, D-G4-4)

| Model | Pairs | Reliable (gap ≤ 1e-2) | Indeterminate | Max additivity gap | D11 meets both | Below J_ref / below ρ_ref | Closest approach (max margin) |
|---|---|---|---|---|---|---|---|
| Random Forest | 1,317 | 1,317 | 0 | 1.7e-8 | **0** | 90 / 0 | 0.077 |
| XGBoost | 1,317 | 1,317 | 0 | 1.1e-5 | **0** | 24 / 0 | 0.178 |

**Reliability:**
- All pairs are numerically reliable under v3-A1.
- The RF float32-threshold problem that motivated v3-A1 did not occur on these candidates: the largest gap is 1.7e-8.

**On the 132 confirmed LIME successes:**
- **No D11 hit:** TreeSHAP meets neither reference on both measures.
- **Top-10 sets:** the median SHAP top-10 Jaccard is 0.82. Only 3 candidates fall below J_ref.
- **Rankings:** the median SHAP Spearman is 0.96, and the SHAP top-1 feature never changes.

**Reading:** the TTL edit moves LIME's explanation of the RF but **not** the model's own TreeSHAP attribution. This is consistent with the rare-bin hypothesis of Section 2: the shift would come from how LIME represents `sttl`, not from what the forest computes. It does not prove that hypothesis.

## 4. Targeted vs random (descriptive only, D-G4-5)

| Model, method | Calls spent | Mean best objective at 25 / 50 / 100 | Gain 25→100 | Benign rejections | Out-of-policy proposals |
|---|---|---|---|---|---|
| RF, shuffled greedy | 100 (all 270 runs) | 0.050 / 0.076 / 0.110 | 0.060 | 129 | 9,333 |
| RF, random | 100 (all 270 runs) | 0.201 / 0.220 / 0.236 | 0.036 | 420 | 0 |
| XGBoost, shuffled greedy | 100 | 0.098 / 0.129 / 0.160 | 0.062 | 392 | 7,652 |
| XGBoost, random | 100 | 0.196 / 0.218 / 0.234 | 0.038 | 1,179 | 0 |
| MLP, shuffled greedy | 100 | 0.051 / 0.074 / 0.100 | 0.049 | 206 | 8,285 |
| MLP, random | 100 | 0.133 / 0.143 / 0.153 | 0.020 | 480 | 0 |

**Equal spend:**
- Unlike G1, every one of the 1,620 runs spent exactly its 100-call cap, so the comparison is at equal spend.
- None stopped early: no local optimum, no attempt limit.

**Objective:**
- **Random leads everywhere:** at 100 calls, the random control's mean best objective is higher than the greedy search's on **every** flow for every model (27/27, no ties).
- **Why random leads:** it changes up to 10 features by up to 50% from the first call. The greedy search moves one feature at a time in steps of 10–50%, so it climbs more slowly. It is still improving at 100 calls (it found its best at a median of call 86–88, against 47–54 for random).

**Confirmed RF flows at 100 calls:**

| Found by | Flows |
|---|---|
| Both methods | 7 |
| Shuffled greedy only | 3 |
| Random control only | 2 |
| Neither | 15 |

- **Runs:** random has more confirmed runs (63 against 24), because more random runs land on candidates that include the TTL edit.
- **Origin of the 132 confirmed candidates:** 93 were found by random runs and 39 by greedy runs.

## 5. Distance to the thresholds (XGBoost and MLP, zero successes)

The thresholds were not changed. The margin is the candidate's held-out mean minus the flow's band minimum. It must be below 0 on **both** measures for D8.

| Model | Candidates beyond the top-10 band | Beyond the Spearman band | Beyond both | Closest candidate (margin top-10 / Spearman) |
|---|---|---|---|---|
| XGBoost | 1 | 5 | 0 | flow 78054: +0.055 / +0.037 (Jaccard 0.48 vs band 0.43) |
| MLP | 68 | 3 | 0 | flow 78054: −0.220 / +0.005 (Spearman 0.858 vs band 0.854) |
| Random Forest (for reference) | 383 | 389 | 304 | flow 105074: −0.216 / −0.151 |

**XGBoost:** it is never within 0.05 of both thresholds at once. Its wide seed noise leaves a large gap.

**MLP:**
- **Top-10 sets:** the MLP's top-10 set often moves past its band, in 68 candidates.
- **Rankings:** the Spearman shift almost never does. On flow 78054 the band is degenerate: all four seed pairs agree perfectly on the top-10 set (band minimum 1.0). The closest candidate misses the Spearman threshold by 0.005, and it also edits `sttl`.
- **Near misses:** the next-closest flows miss by 0.014 (108593) and 0.020 (114574).

## 6. G4 vs G1 on the same 27 flows

**Policy differences:**
- **Features:** G1 `physical_v1` edits only `sbytes`/`spkts`, increases only. G4 edits any of 35 numeric features, `sttl`/`dttl` included, in both directions.
- **Size:** G1 is limited to ≤ 10% and ≤ 5 features (Budget A), or ≤ 25%, ≤ 10 features and an aggregate cap of 1.5 (Budget B). G4 allows ≤ 50% per feature.
- **Derived features and physical rules:** G1 repairs derived features and requires consistency with the checked rules; G4 does neither.
- **Search:** G1's search runs over a physical lattice. G4 uses free greedy steps (0.1/0.25/0.5) or uniform random changes.
- **Common to both:** the scoring code and the bands are identical.

**Comparison:**

| | G1 (physical_v1, Budgets A and B) | G4 (unconstrained_g4_v1) |
|---|---|---|
| Flows with a confirmed success | 0 of 27 for every model | RF 12/27; XGBoost 0; MLP 0 |
| RF best held-out top-10 Jaccard per flow | 0.91–1.00 | 0.51–0.86 |
| Edits that produce the RF successes | not reachable (`sttl` not editable) | `sttl` 254 → 255 plus other features |

**Reading:**
- The G1 null result for RF is consistent with G4. G1 cannot touch `sttl`, and in G4 no RF candidate *without* the 254 → 255 edit meets D8 (0 of 905 candidates).
- **This is the first constraint that matters, identified descriptively:** for RF, the decisive freedom G4 adds is `sttl`, not the larger size of the edits.
- **XGBoost and MLP:** unconstrained edits of up to 50% on 10 features did not produce a D8 success either. For these two models the G1 null result carries over to a far larger edit space.

The per-flow table is in `analysis.json` (`g4_vs_g1.per_flow`).

## 7. Physical status: diagnostic success is not realizability

**Checked rules:** 1,230 of 1,317 RF candidates, 1,197 XGBoost candidates and 1,247 MLP candidates violate at least one checked physical rule. Only 14–16 per model are consistent with the checked rules.

**The 132 confirmed RF candidates:**
- **Physical status:** 128 violate a checked rule and 4 have unverified dependencies. **None is consistent with the checked rules.**
- **The violated rules** are the flow-level identities that G4 does not repair:

  | Rule | Confirmed candidates violating it |
  |---|---|
  | `tcprtt = synack + ackdat` | 88 |
  | `rate = (spkts + dpkts − 1) / dur` | 74 |
  | `dload` formula | 69 |
  | `sload` formula | 66 |
  | `dmean` formula | 66 |
  | `smean` formula | 62 |
  | the observed `sbytes ≥ 28·spkts` bound | 2 |
  | TCP-only fields on a non-TCP flow | 1 |

- **The TTL edit itself is untested by the checked rules.** `sttl` is a single 8-bit header value, and 255 is its maximum. Observing 255 instead of 254 at the sensor would need the packets to arrive without the hop that decremented them. Whether that is achievable depends on the network path and is **not established**.
- **The derived TTL feature was not updated.** `ct_state_ttl` is computed from TTL ranges in the original dataset and was not recomputed (not repaired, by design). The checks do not cover it.

**Conclusion:** G4 shows a *diagnostic* sensitivity of LIME-on-RF to one TTL value. It does not show a realizable attack. No candidate is claimed to be physically valid at the packet level.

## 8. Integrity and reproducibility

| Check | Result |
|---|---|
| Tasks (A1) | 1,620 planned = 1,620 written, specs equal, 0 extra, 0 failed, 0 rule-D skips (all 27 flows detected by all models) |
| Query accounting (A2, A3) | every run: calls ≤ 100 and calls = scored + 1; checkpoint bests recomputed from the saved histories identically in all 1,620 tasks; 162,000 search calls = 162,000 fresh search explanations |
| Held-out cache (A4) | 21,514 lines, 0 unparseable, 0 duplicate keys; SHA-256 `6869bb40…` |
| Run identity (A5) | spec, the 10 code files and the 3 model hashes recorded at launch equal the current files; model hashes unchanged after the run |
| Candidates (A6) | all 3,965 unique checkpoint bests rebuild to their ids, are legal under `unconstrained_g4_v1` and are still attacks |
| Search objective | recomputed in the held-out phase for every candidate; 0 not reproduced |
| Independent recomputation (A7) | 3,894 explanations recomputed from an empty cache: all 304 RF D8 candidates, plus 50 others per model (a seeded sample and the 10 closest to the thresholds), and their originals. All are **bit-identical** to the run's; D8, D14 and every compared metric are exactly equal (RF: 304 D8, 132 D14 reproduced) |
| TreeSHAP recomputation (A8) | D11 recomputed for the same 354 RF and 50 XGBoost candidates: every stored D11 column exactly equal |
| Official test partition | never opened; guard active throughout; `official_test_used: false` |
| Earlier results | G1 run: 0 of 16,533 files changed (manifest); E0 final cache unchanged (`7f2140ac…`); pilot run and PC-2 result unchanged; the G4 protocol and module still equal the pilot's pins |
| Runtime | 29,558 s (8.2 h), single process, BelowNormal priority; AC settings restored automatically at 07:05 (verified) |
| Regression | fast suite 412 of 412 pass after the run (411 before plus 1 new analysis test); v1 baseline file 8 of 8, including the 4 exact v1 replays (identical) |

**One audit detail:** the first audit pass reported value mismatches of at most 1.1e-16 alongside identical explanations and verdicts. The cause was the default pandas CSV reader, which can parse a saved float one unit in the last place off (35,988 values in the run's CSV files). The audit and analysis now read the files with exact (`round_trip`) parsing. After that, every value matches exactly, and the analysis numbers did not change.

## 9. What this result is, and is not

**What it is:**
- Under unconstrained edits (≤ 10 features, ≤ 50%, no repair) and 100 LIME queries, the K1 attacker moves LIME's explanation of the **Random Forest** beyond held-out seed noise, with D14 confirmation, on 12 of 27 flows.
- Every confirmed success, and every D8 exceedance, includes the `sttl` 254 → 255 edit. That edit places the instance in an almost empty LIME bin, which is the leading (not yet proven) explanation.
- D8 exceedances (17 flows) and D14-confirmed successes (12 flows) are reported separately throughout; only the latter count as P1 successes.
- The same attacker does not move the XGBoost or MLP explanations beyond their (wider) seed noise.

**What it is not:**
- Not a physically realizable attack: every confirmed candidate violates a checked rule or has unverified dependencies.
- Not a TreeSHAP result: D11 is 0.
- Not a statement about other edit policies, more queries, the multi-seed attacker (G2), no_ttl39 models or other explainer settings.
- Not inference beyond these 27 conditionally selected flows: the per-cell Wilson intervals are wide (for example 21.5–55.8% at 10/27).

**Methodological point for the thesis (hypothesis):** the RF success appears to depend on the LIME discretizer and on how the training data populate it, which would make it a property of the explanation method's setup as much as of the model. A separate discretization sensitivity study is needed to test this.

## 10. Files

- **Run folder** (`results/v3_runs_g4/g4v3_primary_20261119_045238/`, 75 MB, 1,635 files): kept local and not committed. The SHA-256 of every file is in `results/v3_runs_g4/g4_primary_file_manifest.json`.
- **Committed:**
  - the analysis folder (`analysis.json`, `ttl_diagnostic.json`);
  - the audit;
  - the manifest;
  - this report;
  - the analysis, TTL-diagnostic and audit scripts.
- **Reproduce:**
  - `python experiments/run_guarded.py experiments/unsw_v3_g4_analysis.py results/v3_runs_g4/g4v3_primary_20261119_045238`
  - `python experiments/run_guarded.py experiments/unsw_v3_g4_ttl_diagnostic.py results/v3_runs_g4/g4v3_primary_20261119_045238`
  - `python experiments/run_guarded.py experiments/unsw_v3_g4_audit.py results/v3_runs_g4/g4v3_primary_20261119_045238 --recompute`
