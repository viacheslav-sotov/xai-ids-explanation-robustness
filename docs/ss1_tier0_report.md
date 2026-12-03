# SS-1 Tier 0: sample-selection seed sensitivity of E0 Budget A

**Date:** Nov 19, 2026

**Script:** `experiments/unsw_v3_ss1_tier0.py`, run under `experiments/run_guarded.py`.

**Output:** `results/v3_prep/ss1_tier0/` (`tier0_summary.csv`, `tier0_per_flow.csv`, `overlap.csv`, `run_record.json`).

## What was done

**Draws.** Five 27-flow subsamples were drawn from the frozen 263-flow attack sample, with the unchanged rule `unsw_v3_g1_subsample.draw`:
- 3 flows per attack category;
- stratified by flow type;
- `numpy.random.default_rng(seed)`, with seeds **2026, 2027, 2028, 2029 and 2030**.

**Reproduction check.** Seed 2026 reproduces the frozen G1/G4 subsample exactly, with the same ids, the same order and the same digest (`617cca0f…`).

**Reading the E0 results.** For each subsample and each of the 8 E0 model variants, the final E0 Budget A run (`results/v3_runs_e0/e0_budgetA_20261118_204015`) was **re-read**. E0 had already evaluated every legal Budget-A candidate of all 263 flows, so every subsample's results already exist.
- **Nothing new was computed:** no explanation, model call or search.
- **Inputs unchanged:** all 18 input files (8 summaries, 8 noise-band files, the E0 analysis and the frozen subsample) have identical SHA-256 before and after the run.

## Subsamples

| Seed | Overlap with seed 2026 | Categories | TCP flows |
|---|---|---|---|
| 2026 (frozen) | 27 | 9 × 3 | 23 |
| 2027 | 2 | 9 × 3 | 23 |
| 2028 | 4 | 9 × 3 | 23 |
| 2029 | 1 | 9 × 3 | 23 |
| 2030 | 1 | 9 × 3 | 23 |

- **Pairwise overlaps** between the new subsamples: 0–7 flows (`overlap.csv`).
- **Coverage:** the five subsamples together cover **110 distinct flows** of the 263.

## Results (flow level)

| Variant | Detected flows per subsample | Flows with D8 | Flows with D14 | D14 Wilson 95% upper bound | TreeSHAP D11 flows |
|---|---|---|---|---|---|
| RF full42 | 27 (all seeds) | 0 | 0 | 12.5% | 0 |
| RF no_ttl39 | 26–27 | 0 | 0 | 12.5–12.9% | 0 |
| XGBoost full42 | 27 | 0 | 0 | 12.5% | 0 |
| XGBoost no_ttl39 | 27 | 0 | 0 | 12.5% | 0 |
| MLP full42 | 27 | 0 | 0 | 12.5% | — |
| MLP no_ttl39 | 27 | 0 | 0 | 12.5% | — |
| LR full42 (reference) | 25–27 | 0 | 0 | 12.5–13.3% | — |
| LR no_ttl39 (reference) | 26–27 | 0 | 0 | 12.5–12.9% | — |

- **Undetected flows:** they are excluded from the denominators, as in E0. There are 6 flow–variant cases across the five subsamples, all for RF no_ttl39 or LR.
- **Clopper–Pearson upper bounds:** 12.8–13.7%.

**Distance to the D8 thresholds.** For each flow, the closest candidate's larger margin (candidate value minus the held-out band minimum, for top-10 Jaccard and Spearman; negative means beyond the band). Values are the median over flows, with the range over the five seeds:

| Variant | Median closest margin | Smallest closest margin |
|---|---|---|
| RF full42 | 0.182 (all seeds) | 0.136 |
| RF no_ttl39 | 0.194–0.213 | 0.121–0.171 |
| XGBoost full42 | 0.462 | 0.327–0.365 |
| XGBoost no_ttl39 | 0.423–0.462 | 0.195–0.288 |
| MLP full42 | 0.288–0.333 | 0.107–0.146 |
| MLP no_ttl39 | 0.182 | 0.024–0.122 |
| LR full42 | 0.315–0.333 | 0.255–0.274 |
| LR no_ttl39 | 0.341–0.353 | 0.204–0.239 |

**Beyond the top-10 band alone:** in each of three subsamples (seeds 2027–2029), one MLP no_ttl39 flow has a candidate beyond the top-10 band but not the Spearman band. No other variant has any.

## Reading

- **No seed changes the conclusion.** Every subsample, for every variant and both explainers, has 0 D8, 0 D14 and 0 D11 flows. This is expected: E0 was exhaustive and null on all 263 flows, so any subsample of them is null too.
- **What Tier 0 adds is the spread of the descriptive margins.** It shows how far the 27-flow results sit from the thresholds under different sample-selection seeds.
  - The medians move by at most about 0.05 between seeds.
  - The smallest margins vary more: for MLP no_ttl39, 0.024–0.122, because single flows near the threshold enter or leave a subsample.

## Limitations

- **E0 only.** Tier 0 re-reads Budget-A E0. It does **not** re-run G1 or G4 on the new subsamples, so it says nothing about how sensitive the G1 null or the G4 Random Forest result (12/27 confirmed) is to the sample seed. That would need Tier 1, which has not been run.
- **Not independent samples.** The subsamples are draws from the same frozen 263-flow sample, which was itself drawn once (conditionally selected attacks, detected by every full42 model). Tier 0 therefore varies the subsample, not the population sample.
- **Small n.** With n = 27 per subsample, each null has a Wilson upper bound near 12.5%. The E0 bound on the full 263 flows (about 1.5%) remains the informative one.
