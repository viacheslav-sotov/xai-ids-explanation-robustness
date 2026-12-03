# Run outputs kept outside Git

**Record date:** December 3, 2026.

Some experiment outputs are too large for GitHub. The largest single file is 417 MB, and GitHub refuses any file over 100 MB. These outputs are kept on the authors' machine and are **not** in this repository.

**What is committed instead:** every summary, table, analysis and audit that the paper relies on, plus a SHA-256 manifest listing each file that is kept locally.

## What is kept locally

**21,980 files, about 4.05 GB**, all under `results/`:

| Folder | Files | Size (MB) | Main content |
|---|---:|---:|---|
| `results/v3_runs_e0b/` | 347 | 2,397.7 | E0 Budget B: five shard caches (about 420 MB each), merged per-candidate tables, smoke runs |
| `results/v3_runs_e0/` | 45 | 845.0 | E0 Budget A: three explanation caches (480, 245 and 120 MB), per-candidate tables |
| `results/v3_runs_g1/` | 16,533 | 349.8 | G1: 16,524 per-task search histories, explanation cache |
| `results/v3_runs_g4/` | 3,270 | 145.6 | G4 primary and secondary: 3,240 task histories, checkpoint and held-out tables, caches |
| `results/v3_runs_def1/` | 15 | 124.7 | DEF-1: LIME explanation caches, smoke run |
| `results/v3_runs_disc1/` | 23 | 60.1 | DISC-1: caches per discretization treatment, smoke run |
| `results/v3_runs_def2_adaptive/` | 554 | 44.4 | DEF-2-A: 540 task histories, held-out cache, smoke run |
| `results/v3_runs_g2/` | 552 | 42.4 | G2: 540 task histories, held-out cache, smoke run |
| `results/v3_runs_def2u/` | 563 | 40.4 | DEF-2-U: 540 task histories, held-out cache, smoke run |
| `results/v3_prep/g4_secondary_checks/` | 78 | 1.5 | Replay and interruption checks before G4 secondary; the conclusions are in the tracked `checks.json` |

**Other local-only items, outside the manifests above:**

| Item | Where it is documented |
|---|---|
| Dataset files | Hashes in the main README, Section 12; CIC-IDS2018 in `src/cic/README.md` |
| The eight pinned models | `docs/MODEL_ARTIFACTS.md` |
| Official-test row-level outputs | Hashed in their run folders; never published |

## Where each file is hashed

21,851 of the 21,980 files are listed in the run manifests committed with each experiment. The remaining 129 smoke-test and replay files (2.7 MB) are listed in `results/local_only_smoke_file_manifest.json`.

| Experiment | Manifest |
|---|---|
| E0 Budget A | `results/v3_runs_e0/analysis_budgetA/run_file_manifest.json` |
| E0 Budget B | `results/v3_runs_e0b/e0b_file_manifest.json` |
| G1 | `results/v3_runs_g1/g1_primary_file_manifest.json` |
| G4 | `results/v3_runs_g4/g4_primary_file_manifest.json`, `results/v3_runs_g4/g4_secondary_file_manifest.json` |
| G2 | `results/v3_runs_g2/g2_file_manifest.json` |
| DISC-1 | `results/v3_runs_disc1/disc1_file_manifest.json` |
| DEF-1 | `results/v3_runs_def1/def1_file_manifest.json` |
| DEF-2-A | `results/v3_runs_def2_adaptive/d2a_file_manifest.json` |
| DEF-2-U | `results/v3_runs_def2u/d2u_file_manifest.json` |
| Smoke tests and replays | `results/local_only_smoke_file_manifest.json` |
| Smoke-test runs and one legacy model file left out of this public release | `results/public_release_excluded_manifest.json` |

**Manifest format:** each entry gives a file's size in bytes and its SHA-256. Some manifests also list tracked files, marked `in_git: true`.

## Checking a local copy

```bash
python tools/verify_local_results.py          # hashes every file that is present
python tools/verify_local_results.py --quick  # sizes only
```

**What the checker reports:**
- **In a fresh clone,** the large files show as `missing`, as expected.
- **On a machine that has the outputs,** every file should be `ok`.
- **Small tracked files may show as `eol`.** These are logs and JSON files that were originally written with Windows line endings: Git stores them with LF, while the manifests hash the original bytes. `eol` means the file is identical except for its line endings.

## How .gitignore handles them

The rules are in the section "Large experiment outputs kept on the authors' machine" of `.gitignore`.

**The rules match:**
- task folders;
- `*cache*.jsonl` files;
- smoke-run folders;
- the per-candidate tables of the G1, G4 and E0 runs.

**Files committed earlier stay tracked.** In the development repository, some files inside these folders were committed before these rules were added. The rules affect only untracked files.

## Public release

This public repository leaves out a further 813 tracked files of the development snapshot: temporary smoke-test runs and one legacy model file. They are listed with SHA-256 in `results/public_release_excluded_manifest.json`.

In 49 text files, absolute personal paths were replaced by placeholders. Their original and published hashes are in `results/public_release_redactions.json`. The checker reports these files as `redacted` when the original hash is the one in the run manifest.
