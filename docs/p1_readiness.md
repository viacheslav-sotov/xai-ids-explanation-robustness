# P1: official-test evaluation — pre-flight and readiness

**Date:** Nov 20, 2026.

**Status: ready. Awaiting the final go / no-go. The official test partition has NOT been opened.**

**Protocol:** `docs/validation_protocols_v1.md`, P1, approved Nov 20 with decisions V-1, V-2 and V-4.

## 1. What will run

**Command** (run directly, not through `run_guarded.py`, and wrapped only to record the exit status):

```
.venv\Scripts\python.exe experiments\unsw_v3_official_test.py --official
```

**Runner:** `experiments/unsw_v3_official_test.py`, SHA-256 `5bae6861…`. The same file was used for the dry run below.

**Steps, in the order they are executed:**
1. **Refusals, checked before anything else.** The run stops if:
   - the official-test guard is already installed in the process;
   - the input is not `data/raw/UNSW_NB15_training-set.csv`;
   - `results/v3_official_test/` already holds a run (single use).
2. **Attempt record:** `ATTEMPT.json` is written. An audit hook then counts every attempt to open the official file.
3. **Preparation, before the file is touched:**
   - all eight models are loaded through `load_final_model()`, and each is compared with its pinned SHA-256;
   - the v3 training side is rebuilt, for the duplicate-status endpoint.

   If any attempt to open the official file is counted at this point, the run stops.
4. **The single read:**
   - one `open(…, "rb")`;
   - the bytes are hashed;
   - the standard guard is installed **immediately**, so the process cannot open the file again;
   - a hash mismatch stops the run **before parsing**;
   - the file is then parsed from memory.
5. **Input checks:**
   - 82,332 rows and the required columns;
   - each feature's dtype must equal the training dtype, or be cast only if the values are exactly representable (otherwise the run stops);
   - categorical values not seen in training are counted.
6. **Endpoints:** only the predeclared ones (P1.2):
   - F1, precision, recall, FPR, accuracy, balanced accuracy, ROC-AUC, PR-AUC and the confusion matrix;
   - Wilson intervals;
   - recall per category;
   - results by duplicate status;
   - full42 minus no_ttl39 per model family;
   - a percentile bootstrap (2,000 resamples, seed 8101, the same resamples for every model).
7. **Outputs:**
   - **committed:** `metrics.json` and `manifest.json` (hashes, timings, environment);
   - **not committed (V-4):** `rowlevel/predictions.csv.gz` and `rowlevel/feature_vectors.csv.gz`. Their SHA-256s are in the manifest, and `.git/info/exclude` keeps them out of Git.
8. **Independent audit** from the stored row-level outputs only: `experiments/unsw_v3_official_test_audit.py`. The file is never reopened.

## 2. Pre-flight results

| Check | Result |
|---|---|
| Eight pinned models (loaded and hash-verified in the dry run) | RF `abda2ca0` / `8f270ee3`, XGB `670fbcf2` / `ec41c670`, MLP `6e16abd9` / `99c61498`, LR `ba24a396` / `cc1ae514` (full42 / no_ttl39) ✓ |
| Expected input SHA-256 | `734fe664…0a559`, the same value in the earlier manifests that hashed this file (for example `results/spoofing_pilot/part_b/run_metadata.json` and four others) ✓ |
| Input identity, from metadata only (the file was not opened) | 15,380,800 bytes, last written Sep 29, 2026, one hard link (no other names) ✓ |
| Guard | Active in every dry-run and audit process ("identity lock: True"). The real run refuses to start if it is already installed (tested) ✓ |
| Single-use refusal | Tested on a temporary folder. `results/v3_official_test/` does not exist yet ✓ |
| Read-once and hash-mismatch behaviour | Tested: one open; a mismatch stops before `read_csv` ✓ |
| Unit tests (`tests/test_v3_official_test.py`) | 6/6 pass: AUC and AP equal scikit-learn with ties and weights; Wilson; read-once; refusals; endpoint completeness and determinism; dtype casting |
| Dry run on a stand-in (see §3) | Completed in 73 s; every predeclared endpoint present for all 8 models ✓ |
| Independent audit of the dry run | All point endpoints, confusion matrices, Wilson intervals, category recalls and duplicate splits recomputed with scikit-learn and separate code: 0 mismatches. All bootstrap intervals recomputed with scikit-learn metrics: 0 mismatches. Hashes ✓ |
| P3 committed before P1 (order V-7) | `298b929` ✓ |
| Fast test suite | 445 passed (6 slow deselected) ✓ |
| Earlier results unchanged | E0, G1, G4 primary and G4 secondary manifests re-hashed: 0 changed files. The DEF-2 run folder is committed (`53400a8`) and untouched ✓ |

## 3. Dry run

**Stand-in data:** `results/v3_prep/official_test_dryrun/standin.csv`, SHA-256 `8b5c3b4b…`, not committed.
- 82,332 rows drawn with replacement (seed 8102) from the official **training** partition, so the dry run has the official test file's size and schema.
- Deliberate perturbations exercise the checks: 20 unseen protocol values, 10 label-conflicting duplicates, and the raw "Backdoors" spelling.
- It ran under the guard.

**Result:** `results/v3_prep/official_test_dryrun/dryrun_20261120_103121/`, together with its `audit.json`.
- **Checks exercised:**
  - unseen categories were reported (20 `zz_unseen`, and 1 `PAR` state value absent from the v3 training side);
  - 436 rows in label-conflicting groups were reported;
  - no dtype casts were needed;
  - all 8 models were evaluated.
- **Timings:** 19 s preparation, 73 s total, then 7 min for the audit.
- **The numbers mean nothing,** because the stand-in rows come from the training partition.

## 4. What stays unknown until the real run

- **The content hash.** If it does not match `734fe664…`, the run stops with nothing parsed and is reported to you.
- **Actual dtypes and unseen categories** in the real file. Both are handled by predeclared rules, with no analyst choice.
- **The real run's machine time:** about 1.5 min plus the 7-minute audit.

## 5. Go / no-go

**On "go":**
1. Run the pre-flight once more: clean tracked files, AC power, no other experiment running, `results/v3_official_test/` absent.
2. Run the command above once.
3. Run the audit.
4. Commit `metrics.json`, `manifest.json` and `audit.json`, but not the row-level files.
5. Report the results and stop before P2.

**On a failure after the file was opened:**
- the attempt is recorded and no re-run happens without your approval;
- any fix may only address the failure, with no change to models, thresholds, endpoints or analysis.
