# Evaluating the Robustness of SHAP and LIME Explanations Against Constrained Explanation-Spoofing Attacks in Machine Learning-Based Intrusion Detection Systems

**Authors:** Feven Ghiday and Viacheslav Sotov (as on the paper)
**Affiliation:** Department of Computer Science, Minnesota State University, Mankato, Minnesota, USA
**Contact:** Feven.Ghiday@mnsu.edu, vyacheslav.sotov@mnsu.edu
**Context:** master's research project (2026)

**Main documents:**

| Document | File |
|---|---|
| Research paper | [`paper/XAI_IDS_Research_Paper.pdf`](paper/XAI_IDS_Research_Paper.pdf) |
| Supplementary material (S1–S8) | [`paper/Supplementary_Material.pdf`](paper/Supplementary_Material.pdf) |
| Experiment reports | One verified report per experiment in [`docs/`](docs/); see the table in [Section 6](#6-experiments) |

Every number in this README is taken from the research paper and the result reports in [`docs/`](docs/).

---

## Contents

1. [Overview and motivation](#1-overview-and-motivation)
2. [Background](#2-background)
3. [Research questions](#3-research-questions)
4. [Dataset](#4-dataset)
5. [Models and training](#5-models-and-training)
6. [Experiments](#6-experiments)
7. [Main results](#7-main-results)
8. [Constrained versus unconstrained results](#8-constrained-versus-unconstrained-results)
9. [Limitations](#9-limitations)
10. [Ethical considerations](#10-ethical-considerations)
11. [Installation](#11-installation)
12. [Data setup](#12-data-setup)
13. [Repository structure](#13-repository-structure)
14. [Reproducing the results](#14-reproducing-the-results)
15. [Manifests, audits and files kept outside GitHub](#15-manifests-audits-and-files-kept-outside-github)
16. [Building the paper](#16-building-the-paper)
17. [Authors and contributions](#17-authors-and-contributions)
18. [About this release](#18-about-this-release)

---

## 1. Overview and motivation

Machine-learning intrusion detection systems (IDSs) increasingly show security analysts a feature explanation next to each alert. An explanation is only useful if an attacker cannot easily redirect it.

This project asks: **can a malicious network flow be changed so that the IDS still raises the alert, while the explanation the analyst sees changes beyond the explainer's own run-to-run variation?** A misleading explanation on a correct alert could send the analyst toward the wrong indicators.

The study separates two things that are often mixed together:
- edits that follow checked network-flow rules (a **physically constrained** policy);
- edits that ignore those rules (an **unconstrained diagnostic** upper bound).

A change counts as a success only if it exceeds the flow's own LIME seed-to-seed noise band on held-out seeds **and** is confirmed again on fresh seeds.

## 2. Background

**Intrusion detection system (IDS).** A system that labels network traffic as normal or malicious. Here, a binary classifier labels each network flow (a summary record of one connection, with 42 features) as Normal or Attack.

**SHAP and TreeSHAP.** SHAP attributes a prediction to the input features using Shapley values from cooperative game theory. TreeSHAP computes these values exactly and deterministically for tree models (here, Random Forest and XGBoost).

**LIME.** LIME explains one prediction by sampling perturbed copies of the input, querying the model, and fitting a simple local surrogate model. Because it samples randomly, its explanation varies with the random seed even for an unchanged input. This project uses tabular LIME with 5,000 samples and quartile discretization.

**Explanation spoofing.** An attacker modifies a malicious flow so that:
- the IDS still predicts Attack (unlike evasion, the alert still fires);
- the explanation changes beyond what the explainer's own randomness would produce.

## 3. Research questions

- **RQ1:** To what extent can SHAP and LIME explanations be manipulated through small changes to network-flow features while keeping the IDS model's attack classification?
- **RQ2:** How do realistic network-feature constraints affect explanation-spoofing success compared with unconstrained perturbations?
- **RQ3:** How does explanation robustness vary among Random Forest, XGBoost and MLP classifiers?
- **RQ4:** Can explanation-consistency defenses identify or reduce explanation manipulation without substantially increasing false alarms or computational cost?
- **RQ5:** How do LIME and TreeSHAP explanation changes compare when both are applied to the same flows and candidates and measured with the same ranking-change metrics?

## 4. Dataset

**UNSW-NB15** (UNSW Canberra; Moustafa and Slay, 2015) is a public network-intrusion benchmark generated in a testbed. It provides:
- 42 flow features;
- a Normal/Attack label;
- nine attack categories.

This study uses:
- **the partitioned training file (175,341 records)** for every development and explanation experiment;
- **the partitioned test file (82,332 records)** exactly once, for the predeclared evaluation P1.

**Why not CIC-IDS2018?** The project started on a CSE-CIC-IDS2018 subset (one capture day: Benign, FTP-BruteForce and SSH-Bruteforce). The cleaned subset still contained many exact duplicates, and a logistic-regression baseline reached F1 0.9995. Removing fingerprint features or changing the split left the scores very high. That made the data unsuitable for studying subtle explanation changes, so the project moved to UNSW-NB15. This phase is documented, with every number, in [`src/cic/README.md`](src/cic/README.md).

**Leakage control on UNSW-NB15:**
- In an earlier random validation split, 46.6% of validation rows had an identical feature vector in the training part (64.1% of attack rows).
- The study therefore uses a **duplicate-disjoint split**: 139,520 training and 34,881 validation records, with no shared feature vector.
- The 940 records in label-conflicting duplicate groups are excluded.

## 5. Models and training

**Eight model configurations** = four model types × two feature sets.

| Model type | Role |
|---|---|
| Random Forest | Principal |
| XGBoost | Principal |
| MLP | Principal |
| Logistic Regression | Reference |

| Feature set | Features |
|---|---|
| `full42` | All 42 features |
| `no_ttl39` | Without `sttl`, `dttl` and `ct_state_ttl` |

**Training method:**
- **Tuning:** each configuration was tuned separately by grouped, attack-category-stratified **nested cross-validation** (5 outer and 3 inner folds, F1).
- **Final fit:** each was then refitted on the training side and **pinned by SHA-256**. Scripts refuse a model whose hash differs.
- **Preprocessing:**
  - `proto`, `service` and `state` are one-hot encoded inside each pipeline;
  - the MLP and Logistic Regression scale numeric columns.
- **Reproducibility:** Random Forest inference is single-threaded so that predictions are reproducible.

**Development estimates** (nested-CV mean outer-fold F1; not official-test results):

| Model | full42 | no_ttl39 |
|---|---:|---:|
| XGBoost | 0.9699 | 0.9693 |
| Random Forest | 0.9686 | 0.9684 |
| MLP | 0.9620 | 0.9620 |
| Logistic Regression | 0.9559 | 0.9478 |

The fitted models (about 457 MB) are not in Git; see [`docs/MODEL_ARTIFACTS.md`](docs/MODEL_ARTIFACTS.md).

## 6. Experiments

**Attack sample** (frozen by hash before any attack run):
- **263 flows:** validation-side attack flows detected by all three `full42` principal models (30 per category, 23 for Worms).
- **27-flow subsample** for the search experiments: stratified, 3 per category.

**Success criteria:**

| Criterion | Test |
|---|---|
| **D8 (LIME)** | The mean top-10 Jaccard and the mean Spearman ρ between original and candidate, over held-out seeds 22/33/44/55, must **both** fall below the flow's own seed-noise band |
| **D14** | Repeats the D8 test on fresh seeds 401–404 |
| **D11 (TreeSHAP)** | The TreeSHAP change must reach the original flow's normal SHAP–LIME disagreement |

**Rules:** a success must pass both D8 and D14. The attacker searches with seed 11 and is never judged on a seed it used.

**Policies:**
- **`physical_v1` (constrained):** only `sbytes` and `spkts` are increased, on a 1% grid, up to 10% (Budget A) or 25% (Budget B). `smean`, `rate` and `sload` are recomputed with formulas verified on the training data. Each candidate is labelled:
  - *consistent with checked rules*;
  - *unverified dependencies*;
  - *violates a checked rule*.

  No candidate is called physically valid.
- **`unconstrained_g4_v1` (diagnostic):** changes up to 10 of 35 numeric features by up to 50%, in either direction, with **no repair** of derived features.

| ID | Purpose | Policy | Report |
|---|---|---|---|
| **E0-A / E0-B** | Exhaustive evaluation of every `physical_v1` candidate, Budgets A and B, 263 flows, 8 configurations | Constrained | [`e0_budgetA_report.md`](docs/e0_budgetA_report.md), [`e0b_report.md`](docs/e0b_report.md) |
| **G1** | Targeted (greedy) versus random constrained search, 27 flows, 25/50/100 queries | Constrained | [`g1_primary_report.md`](docs/g1_primary_report.md) |
| **G4** | Unconstrained diagnostic upper bound on the same 27 flows (primary: `full42`; secondary: `no_ttl39`) | Unconstrained | [`g4_primary_report.md`](docs/g4_primary_report.md), [`g4_secondary_report.md`](docs/g4_secondary_report.md) |
| **G2** | Multi-seed attacker (objective averaged over seeds 11, 66 and 77), Random Forest | Unconstrained | [`g2_report.md`](docs/g2_report.md) |
| **RQ5** | Matched LIME versus TreeSHAP ranking change on identical E0 candidates | Constrained | [`rq5_report.md`](docs/rq5_report.md) |
| **DISC-1** | Predeclared intervention on LIME's discretization of `sttl`, on all 1,317 G4 Random Forest candidates | Unconstrained candidates | [`disc1_report.md`](docs/disc1_report.md) |
| **DEF-1** | Defense: display the average of five LIME runs | Unconstrained candidates | [`def1_report.md`](docs/def1_report.md) |
| **DEF-2** | Defense: a screen that flags alerts with unstable LIME explanations (non-adaptive evaluation) | Unconstrained candidates | [`def2_results_report.md`](docs/def2_results_report.md) |
| **DEF-2-A** | Screen-aware attacker that knows the full DEF-2 screen | Unconstrained | [`def2_adaptive_report.md`](docs/def2_adaptive_report.md) |
| **DEF-2-U** | Attacker that builds its own substitute screen (no access to the deployed seeds, threshold or flags) | Unconstrained | [`def2u_report.md`](docs/def2u_report.md) |
| **P1** | Single predeclared evaluation of the eight pinned models on the official test partition | Detection only | [`p1_official_test_report.md`](docs/p1_official_test_report.md) |
| **P2** | Within-capture chronological split versus grouped-random split | Detection only | [`p2_chrono_report.md`](docs/p2_chrono_report.md) |
| **P3** | Synthetic packets read by Argus 3.0.8.2, to check the repair rules | Packet-level check | [`p3_argus_report.md`](docs/p3_argus_report.md) |

## 7. Main results

**Constrained edits (`physical_v1`): no explanation change.**

| Experiment | Result |
|---|---|
| **E0** | No candidate met D8 for any of the eight configurations; D14 was never triggered; no TreeSHAP candidate met D11. <br>• **Budget A:** 271,146 explanations. <br>• **Budget B:** 26,597 unique candidates, 1,169,195 explanations. <br>The flow-level Wilson 95% upper bounds are 1.44–1.47% |
| **G1** | 0 successes in 72 cells (Wilson upper bound 12.5% per cell) |
| **RQ5** | TreeSHAP rankings changed more than same-seed LIME rankings in all four tree variants. This is descriptive and **does not show that LIME is more robust**: same-seed LIME changes are small compared with LIME's own seed-to-seed variation |

**Unconstrained diagnostic (not realizable attacks):**

| Experiment | Result |
|---|---|
| **G4** | The Random Forest's LIME explanation changed and was confirmed on **12 of 27** flows. **Every** D8 candidate raised `sttl` from 254 to 255. No XGBoost, MLP or TreeSHAP candidate reached its criterion. Of the 132 confirmed candidates, 128 violate a checked rule and 4 have unverified dependencies; **none is consistent with the checked rules** |
| **G4 secondary** (`no_ttl39`) | 0 of 27 confirmed for every model |
| **DISC-1** | Merging LIME's `sttl` 254/255 bin, with nothing else changed, removed **all 12** flows (exact McNemar p = 0.00049; supported by the predeclared rule). Whether the bin's rarity alone causes the effect is **inconclusive** |
| **G2** | 11 of 27 flows (a subset of G4's 12) |

**Defenses** (Random Forest `full42`, unconstrained diagnostic, flows of 27):

| Condition | Flows with a confirmed change |
|---|---:|
| G4, no defense | 12/27 |
| G2 (multi-seed), no defense | 11/27 |
| DEF-1, averaged display | 14/27 |
| DEF-2, non-adaptive | 6/27 |
| DEF-2, screen-aware attacker (DEF-2-A) | 7/27 |
| DEF-2, own-substitute attacker (DEF-2-U) | 0/27 |

**What the defense results mean:**
- **DEF-1** did not reduce manipulation, because averaging also narrows the noise band. It costs five LIME calls per displayed explanation.
- **DEF-2** flagged 0.5–2.0% of clean alerts.
- **DEF-2-A:** its successes lay at the threshold and depended on the exact screening seeds.
- **DEF-2-U's zero is a transfer failure of a conservative substitute.** The attacker's own screen rejected every `sttl` 254→255 edit. The deployed screen did **not** detect them: it flagged only 8 of 2,033 candidates.

**Detection did not generalize (P1):**
- **F1:** 0.948–0.970 in development, 0.841–0.894 on the official test partition.
- **False-positive rate:** rose from 7.9–18.1% to 26.5–39.1%; recall stayed at 95.8–98.8%.
- **Capture periods:** a post-hoc check associated most false positives with normal records of the February capture period. This association is confounded and **not causal**.
- **P2:** a within-capture chronological split showed no comparable loss (|ΔF1| ≤ 0.0006 for the principal models).

**Packet-level check (P3):** on synthetic flows, the byte-edit repair rules agreed with Argus. Adding packets necessarily changed byte counts and timing.

## 8. Constrained versus unconstrained results

These two kinds of result must not be confused.

- **Constrained (`physical_v1`): E0, G1 and RQ5.** Under these edits no explanation moved beyond seed noise. This is a scoped negative result for these models, flows, budgets and criteria. **It does not prove that constrained explanation spoofing is impossible.**
- **Unconstrained diagnostic: G4, G2, DISC-1, DEF-1, DEF-2, DEF-2-A and DEF-2-U.** These experiments use edits that ignore physical rules and do not repair derived features. Every successful case relies on raising `sttl` from 254 to 255. Observing TTL 255 instead of 254 at the sensor would require the packets to skip a decrementing hop, which is not established, and `ct_state_ttl` was not recomputed.

**No unconstrained candidate is claimed to be physically valid or realizable. All results are feature-space results.**

## 9. Limitations

- **Dataset:** one benchmark dataset, a testbed capture with known artefacts, including testbed-specific TTL values. No modified UNSW-NB15 flow was regenerated from packets.
- **Search sample:** one 27-flow subsample. The flow-level intervals are wide; for example, 0/27 gives [0, 12.5%] and 12/27 gives 27.6–62.7%.
- **Defenses:** evaluated only for the Random Forest and only on unconstrained diagnostic candidates.
- **Attackers:** a surrogate-model attacker and a substitute screen with a tolerance margin were not run.
- **Explainers:** the MLP has no TreeSHAP explanation, and KernelSHAP was not evaluated.
- **Model comparisons:** `full42` and `no_ttl39` are different trained models, so their differences cannot be attributed to TTL alone.
- **Validation side only:** all explanation and defense results come from the validation side of the training file. Detection quality dropped sharply on the official test partition, where explanation robustness was not measured.
- **Amendments:** they are disclosed in Supplement S1. One audit (DEF-2-A) failed one check before a documented amendment (AU-1).

The full discussion of threats to validity is in Section 6 of the paper.

## 10. Ethical considerations

**Defensive research:**
- This is defensive security research.
- No live network or third-party system was attacked.
- The only observed manipulation is a diagnostic result whose edits violate checked flow-feature rules.

**Data:**
- UNSW-NB15 contains no personal data.
- Its owners grant free use for academic research and require citation of their papers.
- The dataset is **not redistributed** here.

**Official test partition:**
- It was used once, with no tuning before or after.
- Its row-level outputs are kept outside the public repository.
- Earlier incidental accesses are disclosed in the paper (Section 3.1 and Supplement S1) and in [`docs/official_test_access_record.md`](docs/official_test_access_record.md).

**Research practice:** success criteria, samples and seeds were fixed before each run. Null and diagnostic results are reported with the same prominence as positive ones.

## 11. Installation

**Tested environment:** CPython 3.12.0 (64-bit) on Windows 11. [`requirements.txt`](requirements.txt) is the exact `pip freeze` of the environment in which the regression suite passed. It also resolves on Linux with CPython 3.12.

| Package | Version |
|---|---|
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| shap | 0.52.0 |
| lime | 0.2.0.1 |
| numpy | 2.5.3 |
| pandas | 3.0.6 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |
| matplotlib | 3.11.2 |
| numba | 0.67.0 |
| pytest | 9.1.1 |

```bash
git clone <repository URL>
cd <repository folder>
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Optional tools:**
- Argus 3.0.8.2, for P3 only;
- pdfLaTeX with TikZ and pgfplots, for building the paper.

## 12. Data setup

The dataset is **not included** in this repository. Download UNSW-NB15 from UNSW Canberra:
- **Project page:** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Data record:** https://unsworks.unsw.edu.au/entities/dataset/4dc0e35c-6196-4c9d-945a-c50b981e5955

Put the CSV files in `data/raw/` and check their SHA-256 values before running anything.

**The two partition files are swapped by name in this repository.** The code assigns data roles by row count and SHA-256, not by file name.

| File in `data/raw/` | Role | Rows | SHA-256 |
|---|---|---:|---|
| `UNSW_NB15_testing-set.csv` | Official **training** partition (all development and explanation experiments) | 175,341 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `UNSW_NB15_training-set.csv` | Official **test** partition (**locked**; used once, for P1) | 82,332 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| `UNSW-NB15_1.csv` | Raw records (P2 and the capture-period check only) | | `7d851bbeabd27894ce39c8e78835c73341fc946652fb7743b9eff193b55eb511` |
| `UNSW-NB15_2.csv` | Raw records | | `6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8` |
| `UNSW-NB15_3.csv` | Raw records | | `ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640` |
| `UNSW-NB15_4.csv` | Raw records | | `cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a` |
| `NUSW-NB15_features.csv` | Feature descriptions | | `c55f19cceebb6360dc50f44f8a5f246ccefbcf8a6c604ac1ad46e643869cafce` |

The four raw-record files hold 2,540,047 records in total.

**Model binaries.** The eight pinned models are not in Git. [`docs/MODEL_ARTIFACTS.md`](docs/MODEL_ARTIFACTS.md) gives:
- their paths, sizes and SHA-256 values;
- how to verify and load them.

They can be retrained from the documented nested cross-validation configuration (`experiments/unsw_nested_cv.py`).

### Official test partition: locked

The official test partition was opened once, for P1 (`experiments/unsw_v3_official_test.py --official`, November 20, 2026). **Do not run that command again.** Every other script is run through [`experiments/run_guarded.py`](experiments/run_guarded.py), which keeps the file closed.

## 13. Repository structure

| Path | Content |
|---|---|
| [`src/unsw/`](src/unsw/) | Library code. It includes the duplicate-disjoint split (`v3_data.py`) and the model pipelines (`v3_pipelines.py`), as well as `v3_final_models.py` (pinned models and loading). `v3_explain.py` holds LIME, TreeSHAP, the explanation cache and the metrics. `constraints.py` and `physical_repair.py` hold the 42-feature taxonomy and the `physical_v1` repair rules. `official_test_lock.py` is the official-test guard |
| [`experiments/`](experiments/) | One runner, one frozen JSON specification and one independent audit per experiment. `run_guarded.py` runs any script with the official-test guard |
| [`tests/`](tests/) | pytest regression suite (505 tests) |
| [`results/`](results/) | Run folders (`results/v3_runs_*`, `results/v3_validation`, `results/v3_official_test`, `results/v3_prep`). Each holds configurations, analyses, audits and SHA-256 file manifests; large files are kept outside Git (Section 15) |
| [`docs/`](docs/) | One results report per experiment (`*_report.md`), protocols, amendments, readiness reviews and model documentation |
| [`paper/`](paper/) | The research paper and its supplementary material (PDF) |
| [`paper/source/`](paper/source/) | LaTeX sources, build script and the claim checker `verify_claims.py` |
| [`docs/protocols/proposals/`](docs/protocols/proposals/) | Pre-registration proposals behind the E0-B, DISC-1 and DEF-2-U specifications, with their cost benchmarks |
| [`src/cic/`](src/cic/) | README for the historical CIC-IDS2018 phase |
| `src/*.py`, `main.py`, `unsw_nb15_*.py`, `results/metrics`, `results/figures`, `results/leakage_analysis`, `results/step6_*`, `results/spoofing_*` | Earlier project phases (CIC-IDS2018, the first UNSW-NB15 baselines and the v1/v2 pilots). They are not used by the final results, but the v1/v2 replays are part of the test suite |

## 14. Reproducing the results

**Requirements:** the dataset in `data/raw/` and the pinned models (Section 12). Each runner documents its options in its module docstring. Long runs write every task as soon as it finishes and can resume after an interruption.

```bash
# Regression suite (505 tests; needs the training partition and the pinned models)
python -m pytest -q

# Constrained and unconstrained experiments (plan first, then run)
python experiments/run_guarded.py experiments/unsw_v3_e0.py --budget A --plan-only
python experiments/run_guarded.py experiments/unsw_v3_e0b.py --help
python experiments/run_guarded.py experiments/unsw_v3_g1.py --plan-only
python experiments/run_guarded.py experiments/unsw_v3_g4.py --plan-only
python experiments/run_guarded.py experiments/unsw_v3_g2.py --plan-only
python experiments/run_guarded.py experiments/unsw_rq5_analysis.py
python experiments/run_guarded.py experiments/unsw_disc1.py --help

# Defenses
python experiments/run_guarded.py experiments/unsw_def1.py --init
python experiments/run_guarded.py experiments/unsw_v3_def2.py --phase draw
python experiments/run_guarded.py experiments/unsw_def2_adaptive.py --init
python experiments/run_guarded.py experiments/unsw_def2u_draw.py --init
python experiments/run_guarded.py experiments/def2u_attacker.py --calibrate <run>     # then --search <run> --shard i --of 5, then --freeze <run>
python experiments/run_guarded.py experiments/unsw_def2u_evaluate.py --evaluate <run> # refuses a second evaluation

# Independent audit, for example
python experiments/run_guarded.py experiments/unsw_def2_adaptive_audit.py results/v3_runs_def2_adaptive/<run>

# Validation studies (P1 must not be rerun)
python experiments/run_guarded.py experiments/unsw_p2_chrono.py build
python experiments/unsw_p3_argus.py generate --out <dir>
```

**Test requirements:**
- **Data and models:** without the dataset and the pinned models, most tests cannot run.
- **Legacy replays:** they also need the v1 model bundles (`docs/MODEL_ARTIFACTS.md`).
- **E0-B freeze check:** `tests/test_e0b.py::test_spec_approved_and_pins_hold` also reads the local E0 Budget-A run configurations (Section 15).

**Fixed seeds and settings:**

| Item | Value |
|---|---|
| LIME | 5,000 samples, quartile discretizer, kernel width 0.75·√d |
| LIME seeds | Search 11; held-out 22/33/44/55; confirmation 401–404 |
| G2 seeds | 11/66/77 |
| DEF-1 seeds | 301–345 |
| DEF-2 screening seeds | 501–504 (exploratory 511–514) |
| DEF-2-U attacker seeds | 701–704 |
| Search subsample | Seed 2026 (27 flows) |
| TreeSHAP | 100-row background from the training side |
| Decision threshold | P(Attack) ≥ 0.5 |

**Frozen settings:** protocols and specifications (`experiments/*_spec_v3.json`, `experiments/step6_protocol_v3.json`) were frozen before each run. Later changes are dated amendments, listed in Supplement S1.

## 15. Manifests, audits and files kept outside GitHub

**Committed (in Git):**
- code, specifications and tests;
- every results report;
- run configurations and analysis summaries;
- each experiment's independent `audit.json`;
- SHA-256 file manifests.

**Not committed:** about 4.05 GB of run outputs (21,980 files): explanation caches up to 417 MB per file and per-task search histories, plus the dataset files, the model binaries and the official-test row-level outputs. They stay on the authors' machine. **Every one of these run-output files is listed with its SHA-256 value** in one of these manifests:

| Experiment | Manifest |
|---|---|
| E0 Budget A | `results/v3_runs_e0/analysis_budgetA/run_file_manifest.json` |
| E0 Budget B | `results/v3_runs_e0b/e0b_file_manifest.json` |
| G1 | `results/v3_runs_g1/g1_primary_file_manifest.json` |
| G4 | `results/v3_runs_g4/g4_primary_file_manifest.json`, `g4_secondary_file_manifest.json` |
| G2 | `results/v3_runs_g2/g2_file_manifest.json` |
| DISC-1 | `results/v3_runs_disc1/disc1_file_manifest.json` |
| DEF-1 | `results/v3_runs_def1/def1_file_manifest.json` |
| DEF-2-A | `results/v3_runs_def2_adaptive/d2a_file_manifest.json` |
| DEF-2-U | `results/v3_runs_def2u/d2u_file_manifest.json` |
| Smoke tests and replays | `results/local_only_smoke_file_manifest.json` |
| Files of the development snapshot left out of this release (Section 18) | `results/public_release_excluded_manifest.json` |

[`docs/LOCAL_RESULTS_NOT_IN_GIT.md`](docs/LOCAL_RESULTS_NOT_IN_GIT.md) gives the breakdown and explains how to check a local copy against these manifests. The results can be recomputed from the code, the data and the pinned models; the paper's numbers can be checked against the committed summaries without the large files.

## 16. Building the paper

```bash
sh paper/source/build_paper.sh [out_dir]      # paper and supplement (pdfLaTeX); default output paper/source/build/
python paper/source/verify_claims.py         # checks the paper's numbers against the committed results (78 checks)
```

The claim checker reads only committed files, so it runs in a fresh clone without the data or models.

## 17. Authors and contributions

**Feven Ghiday and Viacheslav Sotov** are the authors of the paper. Both are corresponding authors.

**Contributions recorded in the development history** (commit authorship; manuscript writing is not broken down here):
- **Feven Ghiday:**
  - CIC-IDS2018 leakage and artifact analysis ([`src/cic/README.md`](src/cic/README.md));
  - UNSW-NB15 network-feature constraint table (`results/unsw_nb15/network_feature_constraints.csv`);
  - LIME explanations and a SHAP–LIME comparison script for the early Random Forest and XGBoost models;
  - random-perturbation explanation-sensitivity pilot (Part B);
  - Step 6 analysis and visualizations.
- **Viacheslav Sotov:**
  - CIC-IDS2018 baseline pipeline;
  - early UNSW-NB15 model benchmarking, SHAP explanations, the SHAP–LIME comparison and the first feature-constraint code and threat model;
  - v3 data and model pipeline (duplicate-disjoint split, nested cross-validation, pinned models);
  - explanation and constraint library;
  - implementation, runs and independent audits of E0, G1, G4, G2, RQ5, DISC-1, DEF-1, DEF-2, DEF-2-A, DEF-2-U and P1–P3;
  - paper build and claim checks.

## 18. About this release

**Source:** this repository is a release snapshot of the authors' development repository at commit `a38f48a` (December 3, 2026), published with a new Git history of one commit. Nothing in the snapshot was changed except the following.

**Left out:**
- **Temporary smoke-test runs and one model file (813 files, 15.6 MB):** listed with size, SHA-256 and reason in `results/public_release_excluded_manifest.json`.
  - Smoke runs that a kept report cites as evidence are included: DEF-2 readiness, the compatibility check, the E0 smoke run and the P3 check.
  - No model binaries are redistributed.
- **Development materials that are not research evidence** (working drafts and planning notes) remain in the authors' development repository.

**Relocated and renamed:**
- **Paper:** the PDFs and LaTeX sources moved to `paper/` and `paper/source/` under plain names. The PDFs are byte-identical to the verified originals.
- **LaTeX sources:** changed only in the file names of their `\input` lines.
- **Claim checker:** its tables-unchanged check (C4) now reads reference copies of the eight tables (`paper/source/checks/carried_over_tables.tex`) instead of the whole earlier paper text.
- **Protocol proposals:** moved to `docs/protocols/proposals/`.

**Personal paths redacted:** in 49 text files (mostly run logs and training records), absolute paths into the authors' Windows user folder were replaced by `<repo>`, `<local-helpers>` or `<user-home>`. Nothing else in these files changed. `results/public_release_redactions.json` gives each file's original and published SHA-256, and `tools/verify_local_results.py` accepts either.

**Line endings:** `.gitattributes` checks out three source files with Windows line endings: `src/unsw/constraints.py`, `experiments/unsw_spoofing_explanations.py` and `docs/defense_calibration_cp2_cp3_rev.md`. Their SHA-256 values were pinned in that form when protocols were frozen, so the pin checks pass on every platform.

**Dangling references:** some dated reports and one frozen specification name files that are left out or were moved. These references are left as written, so the documents remain the records of how the study was carried out.

**Development history:**
- **Kept here:** dated protocols, amendments (Supplement S1), readiness reviews and audit outputs. They document how the study developed, including the failed first DEF-2-A audit, the failed DEF-2 calibration attempt and the crashed P2 build.
- **Not public:** the full commit history remains in the authors' development repository.

**Paper Section 8** names files as they are laid out in the development repository. Here, the paper sources and the claim checker are in `paper/source/`; `experiments/`, `src/`, `tests/`, `results/` and `docs/` are where Section 8 says.
