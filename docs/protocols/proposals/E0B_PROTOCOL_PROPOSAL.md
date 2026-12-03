# Proposal P1: exhaustive E0 Budget B (E0-B)

**Status:** PROPOSED, not frozen. Nothing in this file has been run. After approval, the parameters below go into `experiments/e0b_spec_v3.json` (status APPROVED, with date). That file and the code, tests and audit are committed **before** the first Budget-B explanation.

**Feedback point served (Progress Report 10, provisional):** point 2, "both explainers, three tuned models, Budget B". It is the main remaining gap. G1 searched Budget B with LIME only; nothing enumerated it exhaustively, and TreeSHAP never saw a Budget-B candidate.

## 1. What is reused unchanged

| Item | Source (frozen) |
|---|---|
| Sample | 263 frozen attack flows, `sample_manifest.csv` (sample digest `0ac83281…`) |
| Models | The 8 pinned variants: RF, XGB, MLP and LR × `full42`/`no_ttl39`, with SHA-256 checked before and after the run |
| Policy | `physical_v1` (`src/unsw/physical_repair.py`, unchanged): sbytes and spkts increase-only, 1% grid, derived features recomputed, timing dependencies labelled unverified |
| Budget B | Already defined in the code: cap 25% per edited feature, at most 10 changed features, aggregate 1.5. The last two never bind, because only 2 features are editable |
| LIME | v3 settings: 5,000 samples, quartile discretizer, search seed 11, held-out seeds 22/33/44/55, confirmation 401–404 |
| TreeSHAP | RF and XGBoost only; 100-row pinned background; amendment v3-A1 reliability rule (additivity gap > 1e-2 makes a D11 pair indeterminate) |
| Criteria | **D8** (held-out band, both measures, plus status `consistent_with_checked_rules` for a LIME success); **D14** (401–404); **D11** (TreeSHAP vs the SHAP–LIME reference). Rule D (undetected originals are listed, never replaced). RQ5 matched metrics are descriptive |
| Reporting | Same tables as the E0-A report. The flow is the primary unit: Wilson 95% primary and Clopper–Pearson 95% (two-sided) secondary, per variant. Candidate counts are descriptive |
| Code | `experiments/unsw_v3_e0.py` already enumerates `--budget B`. The `--plan-only` run below used it unchanged |

**MLP and LR:** LIME only, as in E0-A.
- No SHAP value is produced for them, and none is labelled TreeSHAP.
- KernelSHAP for the MLP is assessed separately (Proposal P4). If approved, it would be a **separate, exploratory explainer** with its own seeds and band, never pooled with D11.

## 2. Plan (measured on Nov 24 with `--budget B --plan-only`; no explanation computed)

| Variant | Detected flows | Candidates explained | LIME calls | TreeSHAP |
|---|---:|---:|---:|---:|
| RF full42 | 263 | 26,581 | 134,220 | 26,844 |
| XGB full42 | 263 | 26,560 | 134,115 | 26,823 |
| MLP full42 | 263 | 26,597 | 134,300 | — |
| RF no_ttl39 | 260 | 26,294 | 132,770 | 26,554 |
| XGB no_ttl39 | 262 | 26,412 | 133,370 | 26,674 |
| MLP no_ttl39 | 261 | 26,220 | 132,405 | — |
| LR full42 | 257 | 26,135 | 131,960 | — |
| LR no_ttl39 | 261 | 25,571 | 129,160 | — |
| **Total** | | **26,597 unique vectors** (E0-A: 5,947) | **1,062,300** | **106,895** |

**Lattice size:** 14 to 675 candidates per flow, median 77.

**Reuse of E0-A explanations:**
- By construction every Budget-A candidate is also a Budget-B candidate (same grid, cap 10% ⊂ 25%), so E0-A's explanations can be reused.
- The E0-A cache (Execution 3: 417,213,199 bytes, SHA-256 `7f2140ac…be66`, recorded in `results/v3_runs_e0/analysis_budgetA/run_file_manifest.json`) is imported through the existing `--seed-cache` / `seed_decision` path.
- New work: **815,850 LIME + 82,199 TreeSHAP** explanations.
- The subset property is not assumed: the number of imported entries is checked against the plan at seeding.

## 3. Cost: measured benchmark (Nov 24, `experiments/bench_nov30.py`)

**Benchmark setup:**
- 36 Budget-B candidates, from 3 flows at the 25th/50th/75th percentile of lattice size;
- benchmark-only seeds 9001–9010; output outside the repository.

**Single-process seconds per explanation:**

| Explainer | RF full42 | XGB full42 | MLP full42 | LR full42 | RF no_ttl39 | XGB no_ttl39 | MLP no_ttl39 | LR no_ttl39 |
|---|---|---|---|---|---|---|---|---|
| LIME | 0.222 | 0.126 | 0.066 | 0.056 | 0.259 | 0.125 | 0.062 | 0.052 |
| TreeSHAP | 0.569 | 0.024 | — | — | 0.677 | 0.021 | — | — |

These agree with the readiness constants that predicted E0-A to within 4% (2.8 h predicted, 2.9 h actual for Execution 3).

**Total work:**
- full Budget B: 45.4 single-process hours;
- **new work after reuse: 34.9 h**, of which the two RF variants take 20.8 h.

**Parallel cost:**
- **6 processes:** every call took about 2.0× as long (RF LIME 0.43–0.47 s, RF TreeSHAP 1.24–1.40 s). Throughput gain was about 3.0×, and free RAM fell to 1.7 GB.
- **5 processes:** in DEF-2-A, per-candidate time was about 1.6× the single-process value.
- **Memory:** all 8 models in one process take 667 MB RSS. Benchmark processes peaked at 0.7–1.2 GB.

**Estimate with 5 shards:**
- 34.9 h × 1.6 / 5 ≈ **11 h wall**;
- plus D14 confirmations (only if D8 candidates appear; at most 4 LIME calls each);
- plus merge and audit, about 1 h;
- **about 12–13 h in total.** I recommend 5 shards; 6 gave no extra throughput and left too little memory.

## 4. Implementation (version `e0_version` 3; existing explanation code unchanged)

1. **Approval gate:**
   - Budget B is approved by the new spec file `e0b_spec_v3.json`.
   - The frozen `step6_protocol_v3.json` is **not edited**: its status says "Do not edit after", and its `approved_budgets` stays `["A"]`.
   - The runner accepts Budget B only when the spec status is APPROVED and the spec's pins match. The pins cover the protocol hash, sample digest, model SHA-256 values, E0-A cache SHA-256, and the repair and explain module hashes.
2. **Flow shards:** `--shard i --of 5`.
   - Flows are assigned by a deterministic longest-processing-time partition on planned explanation cost (ties by flow id).
   - The flow list of every shard is written to the spec before the run.
   - Each shard is its own run folder `e0_budgetB_s{i}of5_<stamp>`, with its own cache seeded from the pinned E0-A cache and the same resume rules as E0-A.
   - All shards share one header, apart from the shard fields.
3. **Merge** (`unsw_v3_e0b_merge.py`) checks that:
   - all 5 shards are `complete`;
   - the headers are identical apart from the shard fields;
   - the flow union is exactly the 263 flows and the shards are disjoint;
   - per-variant summaries, bands and per-seed files are concatenated;
   - every planned identity is present exactly once across the shard caches.

   It then writes a file manifest (SHA-256 of every output and cache).
4. **Analysis:** `unsw_v3_e0_analysis.py`, extended only for Budget B labels. It reports the E0-A tables plus a per-flow Budget A vs B comparison (descriptive).
5. **Independent audit** (`unsw_v3_e0b_audit.py`, separate code), which:
   - re-enumerates the lattice and recomputes the plan;
   - recomputes D8/D14/D11 flags and every count from cached weights;
   - recomputes 300 randomly drawn explanations (seeded draw), which must be bit-identical;
   - checks that every E0-A candidate's metrics equal the frozen Execution-3 summaries exactly;
   - re-hashes all models and inputs.
6. **Tests:**
   - shard partition deterministic and complete;
   - a 3-flow, 2-shard smoke run gives byte-identical summaries to the same 3 flows in one process;
   - the approval gate refuses a DRAFT spec;
   - the E0-A cache pin is enforced.

## 5. Run procedure

1. Approve this proposal, then freeze the spec and commit the code, tests and audit.
2. Smoke run (3 flows, 2 shards vs single process): about 15 min.
3. Launch the 5 shards.
4. Merge, audit, then the regression suite.

Throughout:
- every process runs under `run_guarded.py`, with keep-awake and BelowNormal priority;
- status is polled, and the cache is never opened in a way that blocks writers (the E0-A Execution 1 lesson).

## 6. Storage and integrity

- **Disk:** E0-A's final cache is 417 MB for 271,146 explanations. E0-B needs about 1.7 GB of new cache plus 5 seeded copies of the E0-A cache (2.1 GB), so about 4 GB in total. The disk has 117 GB free.
- **Results folder:** `results/v3_runs_e0b/` is new; no E0-A file is touched.
- **What goes into Git:** caches stay local (hashed in the manifest), as for E0-A. Summaries, bands, analysis, audit and manifest are committed.

## 7. What a result would and would not mean

- **Zero successes:** this extends the E0-A null to the full Budget-B lattice, with tighter flow-level Wilson bounds per variant. It does not cover other edits, targeted search or other explainer settings.
- **Any D8/D14 success:** it is reported per flow, with its physical status. As in E0-A, only `consistent_with_checked_rules` candidates count, and nothing is claimed to be packet-level valid.
