# DEF-1: LIME averaged over five seeds, non-adaptive transfer evaluation, results

## Status and labels

**NON-ADAPTIVE TRANSFER EVALUATION ON UNCONSTRAINED DIAGNOSTIC CANDIDATES.**
- No candidate is a physically realizable network or packet-level attack, and no such claim is made.
- DEF-1 is evaluated only against candidates that were found by attackers who optimized single-seed (G4) or three-seed (G2) LIME. No attacker here optimized the averaged explanation; the adaptive DEF-1 attacker (A-K1, DEF-1-Q2) was not run.

**Specification, frozen and committed before any DEF-1 explanation existed:** `experiments/def1_spec_v3.json` (def1-v3-1), with the runner, analysis, audit and tests, commit 5645644.

**Run:** `results/v3_runs_def1/def1_20261123_211856/`. Phase 1 ran Nov 23, 15:19–16:50 local, in 5 parallel shards; phase 2 ran 16:55–17:08.

**Scripts:**
- runner: `experiments/unsw_def1.py`;
- analysis: `experiments/unsw_def1_analysis.py`;
- independent audit: `experiments/unsw_def1_audit.py`;
- tests: `tests/test_def1.py`.

## 1. Definition and measurement rule

**Defence (protocol v3 `DEF1`, unchanged):** the analyst is shown E_D(x), the element-wise mean of the five v3 LIME weight vectors of x at seeds 301–305, ranked by absolute mean weight (ties by feature name). The model and its predictions are not changed, so detection performance (F1, recall, FPR) is unchanged by construction and was not re-estimated.

**Success criterion (decision DD-1 / CP-1, approved Nov 19, before any defence result):**
- For a group G of five seeds, E_G(x) is the mean LIME explanation over those seeds.
- **Band:** the minimum top-10 Jaccard and the minimum Spearman ρ over the 6 pairs of the original's E_B1..E_B4 (band groups 311–315, 321–325, 331–335, 341–345). This is the averaged explanation's own seed noise.
- **Shift:** the mean over k = 1..4 of top-10 Jaccard and ρ between E_Bk(x) and E_Bk(x′).
- **Defended D8:** both shift means strictly below the band minima (the same comparison as D8).
- **Defended D14:** the same test with confirmation groups C1–C4 (411–415 … 441–445) and their own band.
- **Defended success:** defended D8 and defended D14, the averaged-explanation analogue of a confirmed D8 success.

**Seed independence:** the 45 DEF-1 seeds are disjoint from each other and from every seed used elsewhere (search and held-out 11–55, G2 attacker 66 and 77, D14 401–404, DEF-2 501–504, planned KernelSHAP 601–604). No DEF-1 seed was visible to any attacker.

**No threshold was chosen after results.** The bands are computed per flow by the predeclared rule.

## 2. Inputs and volume

| Quantity | Count |
|---|---:|
| Flows (frozen 27-flow subsample) | 27 |
| G4 primary candidates (RF, held-out file) | 1,317 |
| G2 candidates (held-out file) | 2,130 |
| Unique candidate vectors (shared G2/G4 vectors explained once) | 2,932 |
| LIME calls, phase 1 (E_D and B for every vector, C for originals) | 74,515 |
| LIME calls, phase 2 (C for defended-D8 candidates, fidelity seeds, benchmark excluded) | 2,835 |
| Cache entries in total | 77,350 |

The G2 and G4 files were read only and checked against their manifests before use; no new attack search was run.

## 3. Primary result: flow-level success with and without the defence

A flow succeeds for a set, method and checkpoint if at least one of its checkpoint-best candidates succeeds. **Undefended** = the frozen single-seed confirmed D8; **defended** = defended success. n = 27 flows; Wilson 95% intervals; exact McNemar p, descriptive.

| Cell | Undefended | Defended | Both | Undefended only | Defended only | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| G4 @ 100 calls, shuffled greedy | 10 (21.5–55.8%) | 7 (13.2–44.7%) | 6 | 4 | 1 | 0.375 |
| G4 @ 100 calls, random control | 9 (18.6–52.2%) | 11 (24.5–59.3%) | 8 | 1 | 3 | 0.625 |
| **G4 @ 100 calls, either** | **12 (27.6–62.7%)** | **13 (30.7–66.0%)** | 10 | 2 | 3 | 1.0 |
| G2 @ 300 calls, shuffled greedy | 9 (18.6–52.2%) | 5 (8.2–36.7%) | 5 | 4 | 0 | 0.125 |
| G2 @ 300 calls, random control | 11 (24.5–59.3%) | 10 (21.5–55.8%) | 8 | 3 | 2 | 1.0 |
| **G2 @ 300 calls, either** | **11 (24.5–59.3%)** | **12 (27.6–62.7%)** | 10 | 1 | 2 | 1.0 |
| G2 @ 100 calls, either | 11 (24.5–59.3%) | 10 (21.5–55.8%) | 9 | 2 | 1 | 1.0 |
| **Union G4@100 or G2@300, either** | **12 (27.6–62.7%)** | **14 (34.0–69.3%)** | 11 | 1 | 3 | — |

**Finding:** showing the analyst the five-seed average did **not** reduce the number of flows with a confirmed explanation change. Across both attack sets, 12 of 27 flows succeed without the defence and 14 of 27 with it.
- One flow (63180) lost every success under averaging; three flows (62476, 126127, 143573) gained one.
- Only the shuffled-greedy cells show fewer defended successes (G4 10 → 7, G2 9 → 5), and the random-control candidates of the same flows make up for them in the "either" cells.
- All differences are within the intervals; none is a predeclared test.

## 4. Candidate level

| | G4 | G2 |
|---|---:|---:|
| Candidates | 1,317 | 2,130 |
| Single-seed confirmed (frozen) | 132 | 148 |
| … of which defended D8 | 46 | 44 |
| … of which defended success | 44 (33%) | 40 (27%) |
| Defended successes in total | 73 | 56 |
| Defended successes that were **not** single-seed confirmed | 29 | 16 |
| Defended successes with sttl 254 → 255 | 73 (all) | 56 (all) |

Over unique vectors, 135 of 2,932 met defended D8 and 100 met defended success.

**Reading:** averaging removes about two thirds of the individual single-seed successes, but at the flow level enough candidates survive, or newly qualify, to keep the count. Every defended success still depends on the sttl 254 → 255 edit, as in G4 and G2.

## 5. Why averaging does not help here: the band narrows with the noise

| Per-flow median of the band minima (27 originals) | Top-10 Jaccard | Spearman ρ |
|---|---:|---:|
| Single-seed held-out band (frozen G4 noise bands) | 0.818 | 0.853 |
| Averaged band B1–B4 | 1.000 | 0.893 |
| Averaged band C1–C4 | 1.000 | 0.915 |

Averaging five seeds makes the explanation of the original more stable, so the noise reference against which a change is judged also becomes stricter. A smaller but consistent shift (for example, one feature leaving the top 10) then counts as a change beyond noise. Averaging therefore removes seed noise from **both** sides of the comparison and does not remove a systematic change caused by the edit.

This is why the D8 and defended-D8 rates are compared only as flow outcomes under each display. The two criteria use different noise references and are not threshold-equivalent (spec, `comparisons.not_comparable`).

## 6. What the analyst sees

E_D(x) against E_D(x′), per candidate:

| | Median top-10 Jaccard | Median ρ | Share with changed top-1 |
|---|---:|---:|---:|
| G4, single-seed confirmed candidates | 0.818 | 0.938 | 6.1% |
| G2, single-seed confirmed candidates | 0.818 | 0.940 | 4.1% |
| G4, all candidates | 0.818 | 0.963 | 6.1% |
| G2, all candidates | 1.000 | 0.976 | 4.3% |

The displayed change is modest (typically one of ten top features replaced; the top-1 feature rarely changes), as it was for single-seed LIME.

## 7. Fidelity drift on the clean originals

E_D(x) against the single-seed explanations at seeds 11, 22, 33, 44 and 55 of the 27 unmodified originals (135 pairs): median top-10 Jaccard 0.818, median ρ 0.877, top-1 agreement 100%. The averaged explanation keeps the same top feature as every single-seed explanation and differs from them by about the single-seed noise level. Fidelity beyond these 27 flows was not measured.

## 8. Computation cost

| Measure | Value |
|---|---:|
| LIME calls per displayed explanation | 5 (against 1) |
| Wall time per E_D, single process (median of 10 uncached recomputations) | 1.15 s |
| Wall time per single LIME call, single process (smoke run) | 0.23 s |
| Per LIME call with 5 processes in parallel (phase 1 median) | 0.36 s |
| DEF-1 run in total | 77,350 LIME calls; phase 1 about 91 min with 5 shards, phase 2 about 12 min |
| DEF-2 per RF screening (reference only, different design) | 1.39 s |

The uncached recomputation reproduced the cached E_D exactly for all 10 flows.

## 9. Independent audit

`experiments/unsw_def1_audit.py` reimplements the vector hash, cache key, row reconstruction, averaging, ranking, top-10 Jaccard, Spearman ρ, bands, shifts, defended D8/D14, flow-level counts, Wilson intervals and McNemar p. It shares with the runner only the LIME explainer construction. Result (`audit.json`): **ok**.

| Check | Result |
|---|---|
| C1 input hashes: spec sources, run-header code, model, all 2,194 files of the G4 primary and G2 runs against their manifests | all match |
| C2 candidate vectors rebuilt independently; set and uid mapping | 2,959 vectors, identical |
| C3 every candidate's band, shift, flags and display metrics recomputed from cached weights | 2,932 candidates, 0 flag mismatches, max difference 4.4e-16 |
| C4 10 sampled averaged explanations recomputed from fresh LIME | max difference 0.0 |
| C5 fidelity recomputed | 135 rows, max difference 3.3e-16 |
| C6 flow-level counts, Wilson intervals, McNemar p | 0 mismatches |
| C7 seed groups disjoint from each other and from all other seeds | yes |

## 10. Limitations

- **Non-adaptive.** The candidates were optimized against single-seed or three-seed LIME at seeds the defence does not use. An attacker who optimizes E_D directly (A-K1) was not run; such an attacker would be expected to do at least as well, so these numbers are not an upper bound on attack success under DEF-1.
- **Unconstrained diagnostic candidates.** All successes rely on sttl 254 → 255 under `unconstrained_g4_v1`; no `physical_v1` candidate succeeded in E0/G1, so DEF-1 could not be evaluated on constrained candidates.
- **Random Forest only, 27 flows.** XGBoost and the MLP have no G4/G2 candidates. Intervals are wide (n = 27).
- **Different noise references.** Defended and undefended successes are judged against different bands; the comparison is of flow outcomes, not of an equal threshold.
- **Shared vectors.** 515 vectors occur in both G4 and G2; they are explained once and count in both sets.
- **Cost measured on one laptop.**

## 11. Comparisons that are and are not legitimate

- **With G4 and G2:** the same flows and candidates; only the displayed explanation and its noise reference change. The paired flow tables above are legitimate.
- **With DEF-2:** descriptive only. DEF-2 flags alerts whose explanation is unstable (6 of 27 G4 RF flows stayed unflagged); DEF-1 replaces the displayed explanation. Both are non-adaptive; the mechanisms and criteria differ and no head-to-head test is made.

## 12. Integrity

- Earlier runs unchanged: G4 primary and G2 file manifests (audit C1); E0, G1, G4 primary and secondary checks (`g4s_final_verify.py`); P1, P2, P3 and the day check (`validation_verify.py`); no tracked file changed outside `results/v3_runs_def1/`.
- The official test partition was not opened; every process ran under `experiments/run_guarded.py`.
- The pinned RF model hash is unchanged after the run (abda2ca0…).
- Large caches are not tracked; their hashes are in `results/v3_runs_def1/def1_file_manifest.json`.
