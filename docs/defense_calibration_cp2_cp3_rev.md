# DEF-2 calibration: CP-2 feasibility audit design and corrected CP-3 specification

**Status:** Nov 19, 2026. Documents only: nothing has been loaded, predicted or scored.

**Decisions so far (14:18):**
- **CP-2a:** approved, to run after G4 secondary is verified and the laptop is idle.
- **CP-2b:** approved conditionally; no forced sizes, and the counts are reported before any score.
- **CP-3a:** PAC approved in principle; the simultaneous δ is corrected in section 2 (revision 2).
- **CP-3b:** approved.

**Supersedes** sections 2 and 3 of `docs/defense_calibration_protocol_draft.md` (DD-5/DD-6). That draft's section 3 stated that the empirical-tail rule "controls the family-wise false-alarm rate at about α". That was a statement about the calibration set only, not a guarantee for future alerts. It is withdrawn and replaced by section 2 below.

**Unchanged:**
- **CP-1** (seed groups and call accounting): approved.
- **CP-4** (timing benchmark, after G4 secondary and with the laptop idle): approved.

---

## 1. CP-2: feasibility audit (to run after G4 secondary; counts only)

### What it does

It counts what is available for calibration and evaluation, per model, before any defense score exists.
- It **computes no LIME, TreeSHAP or screening score**.
- The only model calls are batch predictions of the three pinned full42 models (RF, XGBoost, MLP) on the validation side (34,881 rows). Those predictions are needed to know which clean flows produce an alert.
- It runs through `run_guarded.py`; the official test file stays locked.
- It writes `results/v3_prep/def2_feasibility/` (counts, id lists, hashes) and nothing else.

### Population definitions (DD-7)

| Term | Definition |
|---|---|
| Clean alert | an unmodified validation-side flow with P(Attack) ≥ 0.5 under the model being screened |
| Attack-alert stratum (A) | clean alerts whose label is Attack (true positives) |
| Normal-alert stratum (N) | clean alerts whose label is Normal (false positives) |
| Exclusion set X | the 263-flow frozen sample (contains the 27-flow subsample); the 10 v2 pilot ids; flow 74771; every flow whose 42-feature vector hash equals that of one of these |
| Pool P_g | the stratum-g clean alerts not in X |

### Counts reported per model (RF, XGBoost, MLP)

| ID | Quantity | Why |
|---|---|---|
| F-1 | Validation-side rows, alerts, |A|, |N|, before and after removing X | basic feasibility |
| F-2 | Distinct 42-feature vector hashes in P_A and P_N (the **effective** sample size); size distribution of duplicate groups; share of rows in groups of size > 1 | identical vectors give identical scores, so duplicates are not independent observations |
| F-3 | Vector-hash overlap: P with X (must be 0 after exclusion); P with the training side (must be 0 by the split); P_A with P_N (identical vector, different label; counted and excluded from both, as in the 940-row rule) | identity audit |
| F-4 | Composition of P_A by `attack_cat` and flow type; composition of P_N by flow type | representativeness |
| F-5 | Overlap of the alert sets between the three models (shared ids) | per-model populations differ |
| F-6 | **Prevalence:** the fraction of alerts that are Normal, |N| / (|A| + |N|), on the validation side; its Wilson interval | contrasts the calibration design with the observed alert mix |
| F-7 | Tier verdict per stratum and model (size tiers below): **full**, **reduced**, **minimum** or **infeasible** | decides whether CP-3 can run as specified |

### Prevalence: what the balanced design does and does not represent

**The calibration sample is not at deployment prevalence.**
- The design draws the attack-alert and normal-alert strata separately, at fixed sizes.
- Pooling them would weight false-positive normals far above their share of real alerts (F-6), so a pooled false-alarm rate would describe a 50/50 mixture, not deployment.
- The validation side's own Attack/Normal mix is the UNSW-NB15 file's mix, not a real network's, so F-6 is not deployment prevalence either.

**Section 2 therefore controls the false-alarm rate within each stratum separately.** The bound then holds for any mixture of the two strata, whatever the prevalence: if each stratum's rate is at most α, so is any weighted average. Evaluation results are reported per stratum, and as a weighted average only with the F-6 weights, labelled "validation-side alert mix".

### Draw rule (only if the tier is full, reduced or minimum)

1. **Deduplicate:** within each pool, keep one flow per 42-feature vector hash. Use the smallest official id in each group; this is deterministic.
2. **Draw:** with `default_rng(7301)`, per model and per stratum, draw three **disjoint** parts in this order:
   - C_fit (fits the score transform);
   - C_cal (sets the threshold);
   - V (evaluation; untouched until the thresholds are frozen and hashed).
   Draws in A are stratified by `attack_cat`, proportional to P_A, with shortfalls recorded.
3. **Audit before scoring:** the eight checks A-1…A-8 of the earlier draft are run on all three parts. Their disjointness is checked by id and by vector hash, and the manifest is committed.

---

### Size tiers (CP-2b; replaces the earlier sizes)

Sizes are per model and per stratum, counted in deduplicated flows. The tier follows from the eligible pool size m_g.

| Tier | Condition | C_fit / C_cal / V |
|---|---|---|
| Full | m_g ≥ 499 | 100 / 199 / 200 |
| Reduced | 299 ≤ m_g < 499 | 50 / 149 / 100 |
| Minimum | 180 ≤ m_g < 299 | the pool is split 1 : 2 : 2 (floor; remainder to V), so C_cal ≥ 72 |
| Infeasible | m_g < 180, i.e. C_cal would fall below 72 | no primary DEF-2 threshold for this model; reported as infeasible |

**Notes:**
- No size is forced. The tier is assigned from the audit counts, before any score is computed.
- The minimum of 72 for C_cal comes from section 2.3 (α = 0.05, δ_g = 0.025).
- A model's threshold uses both strata, so the model's tier is the lower tier of its two strata.

### 1.x CP-2 readiness (status now)

| Item | Status |
|---|---|
| Definitions, exclusion set, counts F-1…F-7, tiers, draw rule | specified (this document) |
| Inputs it needs | validation-side split (digest `1d4c347d…`); pinned full42 models (RF `abda2ca0`, XGB `670fbcf2`, MLP `6e16abd9`); frozen 263-flow sample (`0ac83281…`); the v2 pilot id list; flow 74771. All exist and are hash-pinned |
| Script `experiments/unsw_def2_feasibility.py` | **not written yet.** Experiment code is not edited while G4 secondary runs. It will be written after the G4 secondary report is verified, with unit tests for the exclusion, deduplication, tier and disjointness logic on synthetic data |
| Run conditions | after G4 secondary is verified and committed; laptop idle; `run_guarded.py`; official test locked |
| Expected cost | three batch predictions over 34,881 rows plus hashing: minutes, single process |
| Output | `results/v3_prep/def2_feasibility/`: counts per model and stratum, category and flow-type composition, duplicate-group sizes, overlap checks, prevalence, tier verdicts. **No scores** |
| Stop point | the counts are reported for review; drawing C_fit/C_cal/V and computing any screening score need separate approval |

---

## 2. CP-3: threshold rule (revision 2: simultaneous δ corrected)

### 2.1 Scores

All four scores lie in [0, 1]; higher means more suspicious.
- **S1a** = 1 − mean pairwise top-10 Jaccard over LIME seeds 501–504.
- **S1b** = (1 − mean pairwise Spearman ρ) / 2.
- **S2a**, **S2b**: the same two comparisons between TreeSHAP and mean LIME. RF and XGBoost only.

The MLP uses S1a and S1b only, so its number of scores is K = 2; for RF and XGBoost, K = 4. The screening seeds are fixed, so each score is a deterministic function of the flow.

### 2.2 Combined statistic T (fixed on C_fit; never uses C_cal or V)

For each score j, let m_j be the maximum of s_j on C_fit, and let F̂_j(t) = #{c ∈ C_fit : s_j(c) ≤ t} / |C_fit|. Define

  u_j(x) = F̂_j(s_j(x)) + max(0, s_j(x) − m_j),  T(x) = max_j u_j(x).

**Why the extra term:** u_j is non-decreasing in s_j and is **not capped at 1**. A score above everything seen in C_fit still ranks above the C_fit maximum, so the transform keeps resolution in the tail where the threshold sits.

**Constant scores.** If s_j is constant (= c) on C_fit:
- u_j = 0 below c, 1 at c, and 1 + (s − c) above c;
- such a score flags only alerts that exceed the constant, and it is listed as degenerate in the run record.

If every score is constant on C_fit, T can still separate values above the constants.

### 2.3 Thresholds per stratum

For stratum g ∈ {A, N}, with n_g = |C_cal,g| and the sorted values T_(1) ≤ … ≤ T_(n_g) of T on C_cal,g:

**PAC order statistic (primary).** k_g is the smallest k ≤ n_g with

  P(Bin(n_g, 1 − α) ≥ k) ≤ δ_g.

The left side equals P(Beta(n_g + 1 − k, k) > α); both forms were checked numerically to agree, to 1e-9, for every k tested. Then:
- τ_g = T_(k_g);
- **deployed threshold:** τ = max(τ_A, τ_N);
- **flag** an alert x if T(x) > τ (strict).

**Feasibility.** k_g exists only if (1 − α)^n_g ≤ δ_g, i.e. n_g ≥ ⌈ln δ_g / ln(1 − α)⌉. If n_g is smaller, the stratum is **infeasible**:
- no threshold is computed for that model;
- α and δ are never relaxed after the counts are seen.

**Primary parameters:** α = 0.05; total δ = 0.05, split δ_A = δ_N = 0.025.

### 2.4 Guarantee and assumptions

**Assumptions:**
- **E1 (i.i.d. within stratum).** The flows of C_cal,g and a future clean alert of stratum g are independent draws from one distribution: the deduplicated, X-excluded, validation-side clean-alert pool of that stratum.
- **E2.** T is fixed before C_cal is seen. C_fit is disjoint from C_cal and V and drawn before them.
- **E3.** The scores are deterministic given the flow (fixed seeds, pinned models).

**Statement 1 (per stratum).** Under E1–E3, with probability ≥ 1 − δ_g over the draw of C_cal,g, the false-alarm rate of τ_g,

  FAR_g(τ_g) = P(T(x) > τ_g | C_cal),

is at most α.
- **Why:** let F be the CDF of T within the stratum and t* = inf{t : 1 − F(t) ≤ α}. FAR_g(τ_g) > α only if τ_g < t*, i.e. at least k_g of the n_g calibration values are < t*. Each value is < t* with probability P(T < t*) ≤ 1 − α, because P(T ≥ t*) ≥ α by the definition of t*. So the failure probability is ≤ P(Bin(n_g, 1 − α) ≥ k_g) ≤ δ_g.
- **Ties:** the argument uses only P(T < t*) ≤ 1 − α, which holds for any distribution, so ties and discrete T leave the bound valid (it becomes conservative). The strict ">" never flags a value equal to τ_g.

**Statement 2 (simultaneous, deployed threshold).** By the union bound, with probability ≥ 1 − δ_A − δ_N = 0.95, both FAR_A(τ_A) ≤ α and FAR_N(τ_N) ≤ α.
- Because τ ≥ τ_g, FAR_g(τ) ≤ FAR_g(τ_g). On that event, the deployed threshold has a false-alarm rate ≤ α **in each stratum**, and therefore under any mixture of the two strata, whatever the prevalence.
- The union bound needs **no independence** between the two calibration samples.

**This is a genuine finite-sample guarantee for the threshold actually deployed, at 95% joint confidence, within the population defined by E1.** It does **not** extend automatically to:
- the official test partition (a known distribution shift; DD-9);
- chronologically later traffic;
- other networks;
- alert streams with duplicates at their natural frequency;
- manipulated inputs. The detection rate on attacks is an empirical estimate only.

**Finite-pool remark.** The pool is finite, and the parts are drawn without replacement. Statement 1 refers to the distribution that E1 describes: a fresh flow from the same pool distribution. Read it as a statement about that source population, not about the specific leftover flows.

### 2.5 Verified numbers (α = 0.05, δ_g = 0.025)

**Computed two ways:**
- the Beta survival function;
- the binomial tail.

**Checked by Monte Carlo** with 200,000 calibration draws (uniform T):
- n = 149: P(FAR > α) 0.0186 (theory 0.0189), E[FAR] 0.020;
- n = 199: P(FAR > α) 0.0089 (theory 0.0094), E[FAR] 0.020.

**Two-stratum simulation** (deployed τ = max; continuous and discrete T): the joint failure rate was ≤ 0.003, below 0.05.

**PAC order statistics** (realized FAR of the deployed threshold is Beta(n + 1 − k, k)):

| n_g | k_g | P(FAR_g > α) | E[FAR_g] | 97.5th percentile of FAR_g |
|---|---|---|---|---|
| 72 (minimum) | 72 | 0.0249 | 1.37% | 4.99% |
| 99 | 99 | 0.0062 | 1.00% | 3.66% |
| 149 (reduced) | 147 | 0.0189 | 2.00% | 4.76% |
| 199 (full) | 196 | 0.0094 | 2.00% | 4.34% |
| 299 | 292 | 0.0165 | 2.67% | 4.76% |

**Minimum C_cal sizes:**

| Setting | Minimum n_g |
|---|---|
| α = 0.05, δ_g = 0.025 (primary) | 72 |
| α = 0.05, δ_g = 0.05 (the earlier, uncorrected split) | 59 |
| α = 0.01, δ_g = 0.025 | 368 |
| per-score Bonferroni, K = 4 (α/4, δ_g/4) | 404 |
| per-score Bonferroni, K = 2 (α/2, δ_g/2) | 174 |

**Correction to the previous draft:** it gave n = 199 → k = 195 for a single δ = 0.05. With δ_g = 0.025 the order statistic is **k = 196**. k is discrete: k = 195 would give 0.0273, which exceeds 0.025.

### 2.6 Sensitivity rows (reported, never used to choose the primary)

| Row | Rule | Feasible at the full tier (n_g = 199)? |
|---|---|---|
| S-a | marginal split-conformal per stratum, k = ⌈(n_g + 1)(1 − α)⌉ = 190: E[FAR_g] ≤ α in expectation over calibration draws, with P(FAR_g > α) ≈ 0.46 for the realized threshold | yes |
| S-b | PAC, α = 0.01, δ_g = 0.025 | no (needs 368): reported as infeasible |
| S-c | PAC with a total δ = 0.10 (δ_g = 0.05) | yes (k = 195) |
| S-d | per-score Bonferroni PAC | RF/XGB no (needs 404); MLP yes (needs 174) |

### 2.7 Evaluation on V (untouched until τ is frozen)

- V is never used for C_fit, T, k_g or τ.
- τ, T's C_fit values and the code hash are committed before V is scored.
- **Reported per stratum:** flagged / |V_g| with Wilson 95% and Clopper–Pearson intervals. This is an **empirical estimate** with sampling error, not part of the guarantee.
- A pooled rate is shown only with the validation-side alert-mix weights from F-6, and labelled as such.

### 2.8 Locked before any score is computed

α = 0.05; δ_A = δ_N = 0.025; the score family per model; T's construction (2.2); the deduplication rule; the tiers; `default_rng(7301)`; the strict ">"; per-model, per-stratum thresholds with τ = max; and the rule that infeasible strata are reported, not relaxed.

---

## Decisions requested

| ID | Decision |
|---|---|
| CP-3a (final) | Approve the PAC rule with α = 0.05 and δ_A = δ_N = 0.025, statement 2 as the claimed guarantee, and the stated assumptions |
| CP-3c | Approve T with the uncapped tail term (2.2) and the constant-score and infeasible-stratum handling |
| CP-2b (final) | Approve the size tiers above (full / reduced / minimum / infeasible) |
