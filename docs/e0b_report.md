# E0 Budget B: exhaustive constrained evaluation, results

**Date:** Nov 25, 2026.

**Result in one line:** across all eight models and about 26,600 constrained candidates per model, no LIME or TreeSHAP explanation changed beyond the explainers' own noise. The independent audit passed.

| Item | Value |
|---|---|
| Spec | `experiments/e0b_spec_v3.json` (e0b-v3-1), frozen at `bfabf8e` before any Budget-B explanation |
| Runner | `experiments/unsw_v3_e0b.py`. Two fixes were made before launch, both found by the preflight: relative paths (`98b947e`); full-batch detection (`e6f75ad`) |
| Merged run | `results/v3_runs_e0b/e0_budgetB_merged_20261125_145953/` |
| Shards | `e0_budgetB_s{0..4}of5_20261124_*` |
| Preflight | `results/v3_runs_e0b/preflight_20261124_211521/` |
| Independent audit | `experiments/unsw_v3_e0b_audit.py`: **passed** (`audit.json`) |

**Scope:** feature space only, under the `physical_v1` policy (sbytes and spkts may only increase, derived features are recomputed).
- Budget B allows up to 25% per edited feature; Budget A allowed 10%.
- No candidate is claimed physically or packet-level valid.
- The official test partition was not used.

## 1. Result

| Variant | Flows detected (Rule D) | Candidates evaluated | D8 (LIME beyond the held-out band) | Confirmed (D14) | TreeSHAP D11 successes | Flows with any success | Wilson 95% upper bound (flows) | Clopper–Pearson 95% upper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RF full42 | 263 | 26,581 | 0 | 0 | 0 | 0 | 1.44% | 1.39% |
| XGB full42 | 263 | 26,560 | 0 | 0 | 0 | 0 | 1.44% | 1.39% |
| MLP full42 | 263 | 26,597 | 0 | 0 | — | 0 | 1.44% | 1.39% |
| RF no_ttl39 | 260 | 26,294 | 0 | 0 | 0 (4 pairs indeterminate, v3-A1) | 0 | 1.46% | 1.41% |
| XGB no_ttl39 | 262 | 26,412 | 0 | 0 | 0 | 0 | 1.45% | 1.40% |
| MLP no_ttl39 | 261 | 26,220 | 0 | 0 | — | 0 | 1.45% | 1.40% |
| LR full42 | 257 | 26,135 | 0 | 0 | — | 0 | 1.47% | 1.43% |
| LR no_ttl39 | 261 | 25,571 | 0 | 0 | — | 0 | 1.45% | 1.40% |

**Coverage:**
- 26,597 unique candidates.
- 1,062,300 LIME and 106,895 TreeSHAP explanations (all 1,169,195 planned identities present).
- No D14 confirmation was needed, because no candidate passed D8.
- About 24% of the candidates per variant (6,327–6,477) are `consistent_with_checked_rules`; the rest have `unverified_dependencies`.
- MLP and LR have no SHAP values. KernelSHAP is deferred and would never be labelled TreeSHAP.

**Rule D:** the same flows are undetected as in Budget A, and they are reported, not replaced. Candidates the model no longer detects (0–872 per variant) are excluded, as in E0-A.

**Budget A vs Budget B:** both have 0 successes on the same 263 flows.
- Budget B evaluates about 4.5× as many candidates (26,597 vs 5,947) and edits up to 25% instead of 10%.
- The flow-level upper bounds are unchanged (about 1.4–1.5%), because the flow is the unit of analysis.
- What Budget B adds: the null now covers the whole Budget-B lattice exhaustively, for LIME and TreeSHAP. G1 only searched Budget B, with LIME.

## 2. Preflight checks (the conditions of Nov 24)

| Condition | Result |
|---|---|
| All 26,597 planned candidates accounted for; plan reproduced exactly | Yes. 1,062,300 LIME / 106,895 TreeSHAP, as in the plan-only output |
| Budget A within Budget B | All 5,947 A candidates are in B with identical vectors. A's detected candidates ⊂ B's for every variant; Rule-D flows identical |
| Reuse mapping | All 271,146 E0-A identities are planned B identities. 271,144 were reused; 2 RF TreeSHAP entries above the v3-A1 reliability threshold were recomputed (`seed_decision`); 898,051 new |
| Identical identities for reused explanations | E0-A header has the same v3_explain, physical_repair, protocol and runner SHA-256, sample digest and split digest. 60/60 sampled reused entries recomputed bit-identically |
| Five resumable shards, no overlapping heavy job | Deterministic longest-processing-time partition (53/52/52/53/53 flows, about 9.5 h planned single-process cost each). No other experiment ran during the shards |
| Frozen hashes and definitions | 14 pinned files, model and sample hashes; D8/D14/D11 code unchanged; official-test guard active |
| Small preflight run | 2 flows in 1 shard vs 2 shards: 24/24 output files and both caches identical |

**Fix found by the first 2-shard check:** Logistic Regression probabilities differed in the last digit, a batch-size effect. Detection now comes from one full-batch computation for every shard, and the repeated check was identical.

## 3. Independent audit (separate code): passed

| Check | Result |
|---|---|
| Lattice re-enumerated | 26,597 candidates (matches the spec) |
| Detection recomputed with the pinned models | Detected candidate set identical for all 8 variants |
| Planned identities present | 100% for every variant. Per variant reused/new (audit count of keys found in the E0-A cache): RF42 37,212/123,852 · XGB42 37,212/123,726 · MLP42 31,050/103,250 · RF39 36,774/122,550 · XGB39 36,978/123,066 · MLP39 30,715/101,690 · LR42 30,565/101,395 · LR39 30,640/98,520 |
| D8, D14, lime_success, D11, TreeSHAP reliability and per-flow success | Recomputed for all 210,370 variant–candidate pairs with own metrics: 0 mismatches |
| Budget-A candidates | Every result column (held-out means, band minima, D8, confirmation, D11 metrics and flags, SHAP gaps) equal to the frozen E0-A summaries: 0 differences in all 8 variants |
| New explanations re-computed | 300 random new entries: 300/300 bit-identical |
| Model and pinned-file hashes | Unchanged |

**Why the audit says 898,049 new and the preflight 898,051:** the audit counts the 2 recomputed TreeSHAP entries as reused because their keys exist in E0-A. The total is identical.

## 4. Run, cost and interruptions

**Wall time:** Nov 24, 16:27 to Nov 25, 08:59 local, about 16.5 h. Shards 0, 2, 3 and 4 completed in about 13 h.

**Shard 1 was stopped twice by the RAM rule.** Both stops were clean and both resumes reloaded the cache; nothing was recomputed or lost.

| Event | Free RAM at the stop | Resumed when |
|---|---|---|
| Nov 24, before the 20:12 check | 0.90 GB | 21:44, with 5.0 GB free |
| Nov 25, before the 01:49 check | 0.96 GB | 04:21, with 3.8 GB free |

**Conditions:** the laptop was plugged in and at 47 °C (thermal zone) throughout; 115 GB of disk stayed free.

**Merge:**
- 1,169,195 cache lines, all unique;
- 0 planned identities missing;
- 0 conflicting duplicates;
- file manifest written.

**Stored locally, not in Git:** the shard caches (about 1.6 GB) and the per-candidate CSV files, all hashed in `results/v3_runs_e0b/e0b_file_manifest.json`.

## 5. What this does and does not show

**Shows:** under `physical_v1` (increase-only sbytes/spkts edits, derived features recomputed, up to 25%), no LIME or TreeSHAP explanation of any of the eight model variants moved beyond the explainer's own noise band, for any of 263 frozen flows and any of about 26,600 candidates.

**Does not show:**
- robustness to other edits or to targeted search beyond G1;
- behaviour under other explainer settings;
- the validity of any packet-level change;
- anything about MLP SHAP.
