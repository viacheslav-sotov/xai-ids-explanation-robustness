# DEF-2: non-adaptive screening evaluation — results

**Date:** Nov 20, 2026

**Run:** `results/v3_runs_def2/def2_20261120_065635`

| Item | Value |
|---|---|
| Runner | `experiments/unsw_v3_def2.py`, SHA-256 `34577cb9…` |
| Protocol | `docs/defense_calibration_cp2_cp3_rev.md` (rev. 2); approvals in `docs/def2_readiness.md` §11; amendment DEF2-A1 in §12 (commit `45b1438`) |
| Frozen draw | `parts.json` `bf3c5aa1…2d3f` |
| Frozen calibration | `thresholds.json` `5e40bd73…d11c` (commit `919354d`) |
| Evaluation output | `evaluation.json` `f0a3d9c1…051c` |
| Independent audit | `evaluation_audit.json`, `evaluation_audit_scores.csv.gz` |

> **Scope.** This is a non-adaptive evaluation.
> - The manipulated candidates were found by the G4 search **without any knowledge of the screen**. The results say nothing about an attacker who knows the screen and its threshold.
> - **No candidate is physically valid at packet level.** They are the feature-space diagnostic candidates of the unconstrained G4 primary run.
> - All data come from the validation side of the duplicate-disjoint development split. **The official test partition was not used.**

## 1. What the screen does

For each alert it computes four statistics:
- **LIME instability over four fresh seeds (501–504):**
  - S1a = 1 − mean pairwise top-10 Jaccard;
  - S1b = (1 − mean pairwise Spearman ρ)/2.
- **LIME–TreeSHAP disagreement (RF and XGBoost only):**
  - S2a = 1 − top-10 Jaccard between TreeSHAP and the mean LIME weights;
  - S2b = (1 − ρ)/2 on the same pair.

**From statistics to a threshold:**
- Each statistic is mapped through the empirical CDF of 200 clean fitting alerts (100 attack, 100 normal). The mapping is uncapped above the fitting maximum.
- T is the maximum of the mapped values.
- A PAC order statistic on 199 clean calibration alerts per group gives τ_A and τ_N (α = 0.05, δ = 0.025 per group, k = 196).
- The deployed threshold is τ = max(τ_A, τ_N). An alert is flagged when T > τ.

**Frozen thresholds:**

| Model | Deployed τ |
|---|---|
| RF | 0.995 |
| XGBoost | 1.01587 |
| MLP | 0.995 |

Nothing was changed after the evaluation started.

## 2. False alarms on untouched clean alerts (primary cost endpoint)

Each group has 200 alerts per model, never used in fitting or calibration. Each model has its own pool of validation-side alerts.

| Model | Normal alerts (false positives of the IDS) flagged | Wilson 95% | Clopper–Pearson 95% | Attack alerts flagged | Wilson 95% | Clopper–Pearson 95% |
|---|---|---|---|---|---|---|
| RF | 1 / 200 (0.5%) | 0.09–2.8% | 0.01–2.8% | 2 / 200 (1.0%) | 0.3–3.6% | 0.1–3.6% |
| XGBoost | 4 / 200 (2.0%) | 0.8–5.0% | 0.5–5.0% | 3 / 200 (1.5%) | 0.5–4.3% | 0.3–4.3% |
| MLP | 3 / 200 (1.5%) | 0.5–4.3% | 0.3–4.3% | 1 / 200 (0.5%) | 0.09–2.8% | 0.01–2.8% |

**Consistency with the calibration guarantee:** all six rates are at or below 2%, and every upper interval bound is at or below 5.05%. This fits the design target: a false-alarm rate of at most α = 5% per group, held with probability at least 1 − δ = 97.5%.

**Flagged attack alerts by category:**
- RF: Exploits 2.
- XGBoost: Analysis 1, Fuzzers 1, Exploits 1.
- MLP: Exploits 1.

**Which statistic triggered the flags on clean alerts:** a mix of S1a, S1b and S2b. No single statistic dominates.

## 3. Random Forest: manipulated candidates (G4 primary)

The G4 primary search found 304 RF candidates that met D8:
- 132 also met D14 (confirmed on seeds 401–404). They come from 12 of the 27 subsample flows.
- 172 met D8 only.

All 304 were rebuilt from their stored changes and screened with the frozen RF threshold.

### 3.1 Primary endpoint: flow-level remaining manipulation success

A flow counts as still successfully manipulated if **at least one** of its D14-confirmed candidates is **not** flagged. This follows the attacker's view: one unflagged candidate is enough.

| | Flows with successful manipulation | Rate of 27 | Wilson 95% | Clopper–Pearson 95% |
|---|---|---|---|---|
| Without the screen | 12 / 27 | 44.4% | 27.6–62.7% | 25.5–64.7% |
| With the screen | **6 / 27** | **22.2%** | 10.6–40.8% | 8.6–42.3% |

**Interception by flow:** six of the 12 flows were fully intercepted (every confirmed candidate flagged), and six were not.

| Flow | Confirmed candidates flagged | Status |
|---|---|---|
| 51431 | 2 / 2 | intercepted |
| 63180 | 18 / 18 | intercepted |
| 72371 | 1 / 1 | intercepted |
| 72893 | 6 / 6 | intercepted |
| 78054 | 4 / 4 | intercepted |
| 94726 | 2 / 2 | intercepted |
| 55149 | 5 / 13 | 8 unflagged |
| 79907 | 19 / 25 | 6 unflagged |
| 105074 | 7 / 15 | 8 unflagged |
| 110617 | 7 / 8 | 1 unflagged |
| 157122 | 21 / 25 | 4 unflagged |
| 168944 | 8 / 13 | 5 unflagged |

**How to read the comparison:**
- The two rates come from the same 27 flows, and the screen can only remove successes. The difference is therefore paired: six flows changed from "manipulated" to "intercepted", and none the other way.
- With 27 flows the two 95% intervals still overlap, so the size of the reduction is uncertain.
- The flows that remain manipulated are mostly those with **many** confirmed candidates: 8–25 per flow, against 1–18 among the intercepted flows. Even a non-adaptive attacker who tries several candidates is more likely to get one past the screen.

Flow 55149 is the worked harm example in `docs/g4_harm_example.md`. The candidate shown there is among its 8 unflagged candidates.

### 3.2 Candidate-level detection (descriptive)

| Set | Flagged | Wilson 95% | Clopper–Pearson 95% |
|---|---|---|---|
| D14-confirmed candidates | 100 / 132 (75.8%) | 67.8–82.3% | 67.5–82.8% |
| D8-only candidates (separate diagnostic group) | 158 / 172 (91.9%) | 86.8–95.1% | 86.7–95.5% |

**Candidate-level intervals are descriptive only.** Candidates cluster strongly within flows: two flows contribute 50 of the 132 confirmed candidates, and candidates of one flow share most of their features. The binomial intervals therefore understate the uncertainty.

The D8-only candidates are **not** successful attacks, because their shift did not survive the fresh confirmation seeds. They are reported only to show how the screen behaves on weaker shifts.

### 3.3 Why candidates are flagged

Of the 258 flagged candidates:

| Triggering statistic | Candidates |
|---|---|
| S1a (LIME top-10 instability) | 183 |
| S1b (LIME rank instability) | 74 |
| S2b (LIME–TreeSHAP rank disagreement) | 1 |

**The screen therefore works almost entirely through LIME's own instability on the edited flows:**
- The four fresh LIME seeds disagree with each other far more on the manipulated rows than on clean alerts.
- The LIME–TreeSHAP disagreement statistics contribute almost nothing beyond that.

**Interpretation:**
- **Consistent with the G4 search:** a candidate that moves LIME's top 10 away from the original's seed band is likely to be a row where LIME itself is unstable.
- **A hypothesis, not tested here:** the TTL edit (sttl 254→255) may put the flow into a sparsely populated discretizer bin. This would explain why the effect concentrates in LIME.
- **The adaptive concern:** an attacker who knows the screen would search for candidates that shift the explanation *without* raising seed instability. This evaluation does not test whether such candidates exist.

## 4. The 27 unmodified original flows

| Model | Flagged |
|---|---|
| RF | 0 / 27 |
| XGBoost | 0 / 27 |
| MLP | 2 / 27 (flows 72371 and 72893, both on S1a) |

**What this shows:**
- **RF:** the 100 flagged confirmed candidates were flagged because of the edits, not because their source flows were already unstable.
- **MLP:** this is a descriptive false-alarm observation on attack flows. It is consistent with the clean attack-alert rate, given only 27 flows. No MLP candidate was screened (§7).

## 5. Runtime and overhead (measured on the laptop, single process)

| Model | Screenings (evaluation) | Seconds | Seconds per screening | Independent re-run, s/screening | Calibration phase, s/screening |
|---|---|---|---|---|---|
| RF | 731 | 1,012 | 1.39 | 1.42 | 1.44 |
| XGBoost | 427 | 235 | 0.55 | 0.55 | 0.55 |
| MLP | 427 | 120 | 0.28 | 0.27 | 0.27 |

**What a screening costs:** four LIME explanations of 5,000 perturbations each, plus one TreeSHAP explanation for the tree models. Model prediction cost was not measured separately.

**Scale:**

| | RF | XGBoost | MLP |
|---|---|---|---|
| Time per alert | about 1.4 s | about 0.55 s | about 0.28 s |
| Alerts per hour, one core | about 2,500 | about 6,500 | about 13,000 |

Screening is therefore feasible for analyst-facing alerts, not for every flow.

The whole DEF-2 run took about 47 minutes of compute: draw about 1.5 min, calibration 22 min, evaluation 23 min.

## 6. TreeSHAP numerical reliability

No row failed the additivity rule (gap ≤ 1e-2), so the I-4 stop was never raised.

**Largest gap, RF:**

| Set | Largest gap |
|---|---|
| Clean normal alerts | 0.0063 |
| Calibration | 0.0075 |
| Clean attack alerts | 0.00075 |
| Candidates and originals | ≤ 1.7e-8 |

**Largest gap, XGBoost:** ≤ 1.2e-5 throughout.

The larger RF gaps occur on clean validation alerts. They are the single-tree threshold ties already documented under amendment v3-A1. They are below the tolerance and did not affect any decision.

## 7. Not screened (fixed before the run)

- **The 16 no_ttl39 MLP candidates (decision I-6).** They come from a different model and would need their own calibration.
- **The G1 near misses (decision I-5).** They were not stored as feature vectors and were not reconstructed.
- **XGBoost and MLP candidates.** The G4 primary run produced none for those models (0 D8).

## 8. Integrity

- **Pre-flight before the evaluation:**
  - `parts.json` and `thresholds.json` matched their stored and approved hashes;
  - the runner was unchanged since commit `919354d`;
  - the model hashes were `abda2ca0` / `670fbcf2` / `6e16abd9`;
  - the LIME settings hash was `2c155978`, with TreeSHAP background 100 rows (seed 42) and tolerance 1e-2;
  - the official-test guard blocked a read.
- **Recorded exit statuses:** the evaluation exited with status 0. The runner refused nothing: every evaluated set passed the DEF2-A1 encoding check before scoring.
- **Independent audit** (separate code; writes only new files):
  - re-screened all 1,585 evaluated rows;
  - rebuilt the G4 candidates from the stored changes;
  - recomputed the transform, flags, Wilson and Clopper–Pearson intervals and the flow-level endpoint.

  Every count, interval and flow-level figure in `evaluation.json` was reproduced exactly. The full re-run also confirms that the screening is deterministic.
- **Checks recorded with the audit:**
  - `thresholds.json` is unchanged after the evaluation;
  - `evaluation.json` cites the frozen thresholds hash;
  - no evaluated clean alert is among the rows excluded by DEF2-A1;
  - the screening counts match.
- **Earlier phase audits** (logs in the run folder):
  - draw: disjointness, exclusions, eligibility, stratification, reproducibility;
  - calibration: own recomputation of the transform, order statistics and thresholds, checkpoint identities, bit-identical spot re-scores.
- **E0, G1, G4 primary and G4 secondary:** unchanged before and after the run (file manifests re-hashed, 0 changes).
- **Run history:** the first draw (`def2_20261120_055101`) failed during calibration on an unencodable normal alert. It was replaced under amendment DEF2-A1 before any calibration or evaluation was completed, and its files are kept as a record.

## 9. Interpretation

**What DEF-2 shows, in the non-adaptive setting:**
- **Low cost:** a seed-instability screen calibrated on clean alerts flags 0.5–2% of untouched clean alerts, within its 5% design bound.
- **Most manipulated candidates are flagged:** about three quarters of the RF feature-space candidates that passed the confirmation test, and over 90% of the weaker D8-only candidates.
- **Unmodified source flows are not flagged** (RF 0/27).
- **About half of the flows are protected:** the share of the 27 flows with at least one successful, unflagged manipulation falls from 12/27 to 6/27.

**Why this is evidence of partial help, not a solved problem:**
1. **Half the manipulated flows remain manipulable.** The reduction is not precisely estimated (overlapping intervals, n = 27).
2. **The screen relies almost entirely on LIME seed instability.** It therefore detects candidates that lie where LIME is unstable, which is also where the G4 search happened to find them. An adaptive attacker who knows the screen could add a stability constraint to the search. This evaluation cannot say how often that would succeed.
3. **Flows with many candidates get through.** Success at flow level rises with the number of candidates an attacker tries, so the candidate-level rate (76%) overstates protection.
4. **The evidence covers RF only.** XGBoost and MLP produced no full42 candidates, so their results bear only on false alarms and runtime.
5. **All candidates are feature-space diagnostics.** None is shown to be realizable as packets. The harm example breaks a checked flow rule.

**Wording suitable for the manuscript:**

> "In a non-adaptive evaluation, a calibrated LIME-instability screen (false-alarm rate 0.5–2% on held-out clean alerts) flagged 76% of confirmed explanation-manipulation candidates and reduced the share of manipulable flows from 12/27 to 6/27. Robustness against an attacker aware of the screen was not evaluated."

**Possible next steps** (not started; each needs approval):
- an adaptive test, with a stability-aware G4 search against the frozen screen;
- a screen that uses TreeSHAP alone where available, to compare cost and coverage.
