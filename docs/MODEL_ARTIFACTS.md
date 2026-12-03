# Model artifacts: the eight pinned v3 models

The study uses eight final models, the nested-CV final refits of four model types on two feature sets.

**Where they are:**
- They are **not in Git**: `*.joblib` is ignored, and the RF files exceed GitHub's 100 MB per-file limit.
- They are **not in the source archive**.
- Nothing has been uploaded or redistributed.

**This file says:** where each model belongs, how to verify it, how to load it, and how to share it.

- **Machine-readable copy:** `docs/model_artifacts_manifest.json`.
- **Checksum list:** `docs/SHA256SUMS_models.txt`.
- **Verification (Nov 24, 2026):** each SHA-256 below was recomputed from the local file. Each equals:
  - the hash pinned in `src/unsw/v3_final_models.py` (`PINNED_SHA256`);
  - the hash in `experiments/step6_protocol_v3.json`;
  - `model_sha256` in the training run's `units/<model>__<feature_set>__final.json`, which is tracked in Git.

## Files

| Model | Feature set | Path (relative to the repository root) | Bytes | SHA-256 |
|---|---|---|---:|---|
| Random Forest | full42 | `results/v3_runs/nested_cv_20261118_002142/models/random_forest_full42.joblib` | 200,112,695 | `abda2ca069cc6c9e1d6ce90f9bf5d2ee8e2e8f9374a7840c7c7c6bbf4d4ed757` |
| Random Forest | no_ttl39 | `results/v3_runs/nested_cv_20261117_221501/models/random_forest_no_ttl39.joblib` | 247,511,239 | `8f270ee3597289f22320d25908d866cd0d21194ce7a7a06b574b182313b1c7d4` |
| XGBoost | full42 | `results/v3_runs/nested_cv_20261118_002142/models/xgboost_full42.joblib` | 2,863,631 | `670fbcf2b1ac6c7610452ed07bd447f05568e899dd1630da4c9d3e05cf6332a2` |
| XGBoost | no_ttl39 | `results/v3_runs/nested_cv_20261117_221501/models/xgboost_no_ttl39.joblib` | 2,290,937 | `ec41c67035f845541f5c27ba2ed9efc702789b1042045b39b57c7309ea876c0c` |
| MLP | full42 | `results/v3_runs/nested_cv_20261118_020018/models/mlp_full42.joblib` | 1,994,839 | `6e16abd95d0a240738d2faac7325d0fd2098322cfa4b2c4cafc040523feccba7` |
| MLP | no_ttl39 | `results/v3_runs/nested_cv_20261118_020018/models/mlp_no_ttl39.joblib` | 1,976,135 | `99c614981ca17306b81d668b8f931aa7a1cb373d438b6ed561ea1144ea9a55ff` |
| Logistic Regression | full42 | `results/v3_runs/nested_cv_20261118_002142/models/logistic_regression_full42.joblib` | 8,502 | `ba24a396fcd383002ca5e2889e5aa1956b60dbd04b3abfe14485c61cf5eaac01` |
| Logistic Regression | no_ttl39 | `results/v3_runs/nested_cv_20261117_221501/models/logistic_regression_no_ttl39.joblib` | 8,406 | `cc1ae514afa7fe2d9f7b7043d4490fc3054ecd3a2e14feb6e1dcd41db68d642d` |
| **Total** | | | **456,766,384** (≈ 457 MB) | |

**What each file holds:** a joblib dictionary with the fitted scikit-learn `Pipeline` (preprocessing plus model) and its `best_params`.

**Library versions used to write them:** Python 3.12.0, scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0 and NumPy 2.5.3. Other library versions may fail to load the pickles or may change predictions, so install `requirements.txt` first.

## Installing and verifying

1. Put each file at the path in the table. Create the `models/` folder if needed: the run folders and their `units/` training records are tracked, but `models/` is not.
2. Verify the files.

**Linux/macOS:**

```bash
sha256sum -c docs/SHA256SUMS_models.txt
```

**Windows PowerShell:**

```powershell
Get-Content docs\SHA256SUMS_models.txt | ForEach-Object {
  $h, $p = $_ -split '  ', 2
  if ((Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -eq $h) { "OK  $p" } else { "FAILED  $p" } }
```

## Loading

Load models only through the library:

```python
from src.unsw.v3_final_models import load_final_model
fm = load_final_model("random_forest", "full42")   # also: xgboost, mlp, logistic_regression x full42, no_ttl39
proba = fm.predict_attack_proba(X)                 # X: DataFrame with the 42 protocol columns; Attack if proba >= 0.5
```

**What `load_final_model` checks:**
- **Before unpickling**, it checks that the file's SHA-256 equals both the pinned and the recorded hash.
- **After loading**, it checks:
  - that the stored `best_params` equal the training record;
  - that the preprocessing uses exactly the protocol feature set.
- **Determinism:** it fixes the inference settings used in every experiment.

Any mismatch raises `FinalModelError`.

**Security:** joblib files are pickles, and loading a pickle can run code. Load only files whose SHA-256 matches this table. The library hash check runs before unpickling for this reason.

## Legacy v1 bundles (tests only)

Two model bundles from the earlier v1 phase are not used by any v3 result. The legacy v1/v2 infrastructure tests need them: without them, 9 tests fail and 59 error.

| File | Bytes | SHA-256 | In Git |
|---|---:|---|---|
| `results/models/random_forest_validation_pipeline.joblib` | 186,109,619 | `4e49f17d9b19747af9e4da472866c4385062d8018582bd7b4872983aefd56531` (equals the v1 manifest) | No (ignored) |
| `results/models/xgboost_validation_pipeline.joblib` | 833,010 | `83a34c617a41b886b628ed01257994360f36e8c6863edbc439ee4b201ac4f4b1` | Yes (since 49cbc83, Oct 14); left out of the source ZIP as a model binary |

If they are shared, share them with the same route and checksum check as the pinned models.

## Sharing: recommendation

**Do not put the models in the source ZIP:**
- they would raise its size from a few MB to about 457 MB;
- they are not needed to read or check the code;
- every reported number can be checked against the committed summary tables and audits without them.

| Purpose | Recommended route | Why |
|---|---|---|
| **CIS631 submission (instructor only)** | A separate archive `v3_models.zip`, preserving the relative paths above, plus `SHA256SUMS_models.txt`. Shared as a restricted link (view or download for the instructor) from the university's cloud storage. The link goes in the README or the submission note | Private and needs no public release decision; the hashes make the copy verifiable |
| **Later public reproducibility package** | A **Zenodo** record with the eight files and the checksum list | Permanent DOI that can be cited in the paper. Zenodo allows up to 50 GB and 100 files per record ([Zenodo](https://support.zenodo.org/help/en-gb/1-upload-deposit/80-what-are-the-size-limitations-of-zenodo)) |
| **Alternative, once the repository is public** | **GitHub Release** assets on the project repository | Each file must be under 2 GiB, with no total limit ([GitHub Docs](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)). Release assets are not versioned with the code in the same way as a DOI record |

**Before any public release:**
1. Check the UNSW-NB15 licence terms for models trained on the dataset.
2. Agree with the co-author.
3. Add a LICENSE file to the repository. None exists yet.

Git LFS is not recommended: it adds storage quotas and a tool dependency, and it gives no advantage over a release or archive record for eight fixed files.
