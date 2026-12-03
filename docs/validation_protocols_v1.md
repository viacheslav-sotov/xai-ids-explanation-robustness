# Remaining validation work: proposed protocols

**Status:** frozen proposal (version 1, Nov 20, 2026). **Awaiting approval. Nothing here has been run.** Any change after approval is made as a dated amendment.

**Fixed rules (apply to every study):**
- No result of these studies changes any earlier result: E0, G1, G4, SS-1, DEF-2 or the manuscript numbers.
- Models, hyperparameters, thresholds and seeds are frozen before each run.
- Every run goes in its own folder, with a manifest of SHA-256 hashes.
- Runs are audited independently before they are reported.

## 0. Execution order and why

| Step | Study | May start when | Touches the official test records? |
|---|---|---|---|
| 1 | **P3**: synthetic Argus feature-consistency check | after approval (independent of the data) | no. Only synthetic packets; no UNSW-NB15 data |
| 2 | **P1**: single official-test evaluation (D10) | after approval, a code review, the tests and a dry run on a synthetic stand-in file | **yes, once** |
| 3 | **P2**: chronological, detection-only robustness study | only after P1's outputs are hashed, audited and committed | **indirectly.** Its raw source files contain the official-test records (see P2.1) |

**Why P2 must follow P1.** The raw files that P2 is built from contain the records that form the official test partition. If P2 ran first:
- models would be trained and evaluated on data that includes official-test records;
- its results could influence decisions taken before the single test evaluation.

Running P1 first, with every model, metric and analysis frozen, guarantees that nothing learned in P2 can alter P1. P2 is reported separately and never pooled with P1.

**P3** does not use UNSW-NB15 data, so it can run at any time. It is placed first because it is cheapest, and because it informs only the limitations text.

---

## P1. One predeclared evaluation of the eight pinned models on the official test partition

### P1.1 What is evaluated

**The eight final protocol-v3 models**, loaded only through `load_final_model()`, which verifies each SHA-256:

| Model | full42 | no_ttl39 |
|---|---|---|
| Random Forest | `abda2ca0…d757` | `8f270ee3…c7d4` |
| XGBoost | `670fbcf2…32a2` | `ec41c670…6c0c` |
| MLP | `6e16abd9…cba7` | `99c61498…55ff` |
| Logistic Regression (reference) | `ba24a396…ac01` | `cc1ae514…642d` |

**Data:**
- `data/raw/UNSW_NB15_training-set.csv`. The file names are swapped: this file holds the official test partition, 82,332 rows.
- The expected SHA-256 is `734fe664…0a559`, as recorded in earlier manifests. It is verified as the first operation of the run, on the same bytes that are then parsed. On a mismatch the run stops and no metric is computed.

**Decision threshold:** P(Attack) ≥ 0.5, as in all earlier work. No threshold is tuned.

**Preprocessing:**
- Identical to training: the 42 features in protocol order, and the binary label as the target.
- `attack_cat` is used only for subgroup reporting.
- Categorical values not seen in training are handled by the pipelines' one-hot encoders (ignored). Their count is reported per feature.
- No row is removed. Label-conflicting duplicate groups inside the test file are reported, not excluded.

### P1.2 Endpoints (all predeclared; nothing else is computed)

**Primary, per model:**
- the F1 score for the Attack class on all 82,332 rows;
- with it, precision, recall (detection rate), false-positive rate, accuracy and balanced accuracy, plus the confusion matrix.

**Secondary, per model:**
1. **ROC-AUC and PR-AUC.**
2. **Recall per attack category.**
3. **Results split by duplicate status:** rows whose exact 42-feature vector occurs on the v3 training side, against rows whose vector does not. This was recommended in WS1b and measures how much of the score comes from memorised vectors.
4. **The TTL comparison:** the full42 minus no_ttl39 difference per model family, for F1, recall and FPR.

**Uncertainty:**
- Wilson 95% intervals for recall, precision, FPR and accuracy.
- A percentile bootstrap for F1, the AUCs and the paired full42 − no_ttl39 differences: 2,000 resamples of rows, seed 8101, with the same resamples used for every model.

**No hypothesis test is predeclared,** and none is reported. All eight models are reported; none is selected or omitted.

**Not part of P1:**
- explanations;
- attacks or any test flow used as an attack sample;
- DEF-2 screening;
- re-tuning, recalibration or any change to a model.

*Optional decision O-1:* adding DEF-2's false-alarm rate on 200 + 200 clean test alerts per principal model. It would cost about 25 minutes of machine time. **Default: not included.**

### P1.3 Procedure

1. **Freeze.** Commit the approved protocol and the evaluation script `experiments/unsw_v3_official_test.py`.
2. **Test without the file.** Run unit tests on a synthetic stand-in CSV with the test file's schema. Then do a dry run on that stand-in through the same code path.
3. **Pre-flight:**
   - model hashes;
   - clean working tree;
   - no earlier P1 output folder;
   - AC power, memory and disk.
4. **Single use.** A dedicated entry point opens the locked file exactly once, in read-only binary mode:
   - it hashes the bytes, parses them from memory and closes the file;
   - it then installs the standard guard, so the process cannot open the file a second time;
   - it refuses to run if `results/v3_official_test/` already contains a run.

   The existing guard module is not modified.
5. **Outputs:**
   - per-row predictions, probabilities, labels, categories and duplicate status for all eight models, keyed by row number, so that later audits never reopen the file;
   - the metrics with their intervals;
   - the manifest and the hashes.
6. **Independent audit** from the stored per-row outputs only: recompute every metric and interval and check the hashes.
7. **Commit,** then integrate into the manuscript.

**Failure rule:** if the run fails after the file was opened:
- the attempt is recorded and disclosed;
- a re-run needs approval, and may only fix the failure, with no change to models, thresholds, metrics or analysis;
- the diff of any fix is published with the results.

**Disclosure carried into the paper:** the earlier accesses listed in `docs/official_test_access_record.md` and the manuscript (§6.2).

### P1.4 Cost

| | Estimate |
|---|---|
| Active work | about 3–4 h: the script, tests, dry run, audit and report |
| Machine time | under 15 min: prediction on 82,332 rows × 8 models plus 2,000 bootstrap resamples |

---

## P2. Chronological detection-only robustness study (after P1)

### P2.1 Do the source files contain official-test records?

**Yes.** This is documented, and it is consistent with our own checks.

**What the dataset documentation and WS1b show:**
- The four raw files `UNSW-NB15_1..4.csv` (2,540,047 records) hold every UNSW-NB15 record.
- The official partitions were drawn from these records.
- WS1b (`results/ws1b_time_split/`, commit `156a7d9`) linked the official **training** partition to the raw records without opening the test file:
  - 75,087 rows linked to exactly one raw record, with label, category and 19 further features agreeing 100% on these links;
  - the remaining rows match several identical raw records.

**What was not done:** the official **test** partition was never opened, so the exact overlap of its 82,332 rows with the raw records has not been measured. Measuring it would require opening the locked file.

**Consequences:**
1. P2 is a **self-contained** study. Its own later time block is its test set.
2. P2 runs **only after P1 is frozen**.
3. P2's results are never pooled with P1's, compared as if they were the same test, or used to change P1.
4. The overlap is disclosed in the paper as "expected but not quantified". *Optional decision O-2:* after P1 is committed, quantify it by reusing P1's stored per-row feature vectors, without reopening the file. That needs the vectors to be stored in P1 step 5. **Default: store them, and quantify only if approved.**

**Earlier contact with the raw files:** WS1b's earlier read was descriptive only. It counted and linked records; no model was trained.

### P2.2 Design (scenario S2 from WS1b)

**Source:** the Feb 18, 2015 capture period only. It has attacks in every hour and all nine categories on both sides of the cut.

**Cleaning** (as specified in WS1b):
- strip and normalise the category spellings (Backdoors → Backdoor);
- fill the blank `ct_flw_http_mthd`, `is_ftp_login` and `ct_ftp_cmd` with 0;
- rebuild `rate` = (spkts + dpkts − 1)/dur (0 if dur = 0);
- map the raw columns to the 42 model features with WS1b's renames.

**Mapping check before any training:** on the WS1b uniquely linked training-partition rows, all 42 mapped features must agree with the partition values (the blank-filled features included). Any feature with less than 99.9% agreement stops the study for review.

**Time cut:** records ordered by `Stime` (ties broken by file order).
- The earlier block is the first 80% of the Feb 18 time span; the later block is the last 20%.
- The cut time is fixed from the time span alone, before any label is looked at by side.

**Duplicates and conflicts:**
- Remove label-conflicting duplicate groups (as in v3).
- Remove from the later block every record whose 42-feature vector occurs in the earlier block, and report the count.
- Within a block, duplicates are kept, as on the v3 training side.

**Sampling** (fixed seed 8201, stratified by label and category within each block):
- Each block is subsampled to the official training partition's normal share (31.9%), keeping the Feb 18 attack-category mix.
- The total size matches the official training partition: 175,341 records, split by the cut proportions.
- The sizes and category counts of both blocks are reported before training.

### P2.3 Models and conditions

**Models:** the eight model configurations with their frozen nested-CV hyperparameters (`best_params` from the v3 runs), refitted with random_state 42. There is no re-tuning and no threshold change (0.5).

| Condition | Train on | Evaluate on |
|---|---|---|
| **T (primary)** | the earlier block | the later block |
| **R (comparison)** | a duplicate-grouped random 80/20 split of the same sampled Feb 18 records (seed 8202) | its random 20% |

R uses the same training size, so T − R estimates the effect of temporal ordering within this capture.

**Endpoints:**
- for T and R: the P1 metric set with the same intervals;
- the T − R difference per model, with a percentile bootstrap (2,000 resamples, seed 8203);
- per-category recall on the later block.

All reported as descriptive; no hypothesis test is predeclared.

**Excluded:**
- no explanations, attacks or DEF-2 (detection only);
- no S1 cross-day condition. S1 is an optional decision, O-3, and not recommended: day 1 has attacks only in its first 2.3 hours, with 24 Worms records.

### P2.4 Interpretation limits (stated in advance)

- The later block comes from the same 12-hour capture and the same traffic generator, so this is a weak form of temporal shift.
- Its records overlap the official test partition (P2.1).
- Its class mix is set by the sampling rule.
- The P2 models are refits, not the pinned models of P1. P2 says nothing about how the pinned models perform.

### P2.5 Cost

| | Estimate |
|---|---|
| Active work | about 5–7 h: data build with the mapping check, training wrapper, audit and report |
| Machine time | about 1.5–2.5 h on the laptop: reading the raw files about 5 min; 16 refits, of which the MLP and RF dominate; evaluation and bootstrap about 10 min |

---

## P3. Limited synthetic packet-level feature-consistency check with Argus

### P3.1 Question and scope

**The question:** when packets of a flow are padded, or packets are added, do Argus-generated flow features change the way the `physical_v1` repair assumes?
- the repaired features: `sbytes`, `spkts`, `smean`, `sload` and `rate`;
- the features whose changes are unverified dependencies: `dur`, `sinpkt`, `sjit` and `tcprtt`/`synack`/`ackdat`.

**Explicitly not claimed:**
- **No validation of UNSW-NB15 packets.** The UNSW-NB15 pcaps are not used, because they are not available here.
- **No match to UNSW-NB15's tooling.** UNSW-NB15's exact Argus version and configuration, and its 12 additional feature algorithms, are not reproduced.
- **No realizability claim.** The check does not show that any G4 or E0 candidate is realizable.

The result can only support or contradict the repair formulas at the level of Argus's own feature definitions. A mismatch is reported, and any policy change would be a new, separately named policy; no earlier result changes.

### P3.2 Tools

- **Argus** (`argus-server` 3.0.8.2 and `argus-client` 3.0.8.2, Ubuntu packages; availability checked in the cloud workspace, not installed yet), to turn pcaps into flow records.
- **`ra`**, to print the fields: SrcBytes, SrcPkts, Dur, SrcLoad, SrcRate, sMeanPktSz, SIntPkt, SrcJitter, sTtl, TcpRtt, SynAck, AckDat.
- **Scapy 2.6.1**, to write pcaps offline.

Nothing is sent on any network; everything runs in an isolated workspace.

### P3.3 Design (fixed in advance)

**Base flows: 24 synthetic flows.**
- Protocols: TCP with a full handshake and teardown, and UDP request/response.
- Source packet counts: 4, 10 and 40.
- Payload sizes: small and large.
- Inter-packet gaps: regular and jittered, with fixed seeds.
- Source TTL: 254 and 62.

**Edits per base flow, mirroring `physical_v1`:**
- **Byte increases:** source payload padding raising `sbytes` by 1%, 5%, 10% and 25%, spread evenly over the source packets.
- **Packet increases:** added source packets raising `spkts` by about 10% and 25%, under two timing rules: appended after the last source packet at the median gap, or inserted mid-flow at the median gap.
- **Combined:** both edits at Budget A's maximum (10%).

**Comparison:** for every edited flow, the Argus-measured values are compared with the values predicted by the repo's `physical_v1` repair functions, applied to the Argus-measured base flow.
- **Repaired features** (`smean`, `sload`, `rate`): agreement within each field's printed precision, or a relative tolerance of 1e-6.
- **Unverified features** (`dur`, `sinpkt`, `sjit`, `tcprtt`): report whether and by how much they change.
- **Byte accounting:** record whether `sbytes` counts headers, so that "+k% sbytes" can be related to payload bytes.
- **TTL probe** (descriptive): confirm that the reported `sTtl` is the IP header value written to the pcap. This says nothing about network paths.

**Endpoints:**
- the agreement rate per feature and edit type, over 24 base flows × 9 edits;
- a list of every mismatch with its size.

Everything is deterministic, so there are no intervals.

### P3.4 Cost

| | Estimate |
|---|---|
| Active work | about 4–6 h: generator, Argus field mapping, comparison and report |
| Machine time | under 30 min, including installation |

---

## Decisions requested

| ID | Decision | Recommendation |
|---|---|---|
| V-1 | Approve P1 as specified (endpoints, intervals, single-use procedure, failure rule) | approve |
| V-2 | O-1: DEF-2 false alarms on official-test alerts in P1 | not included |
| V-3 | Approve P2 (S2 design, sampling rule, conditions T and R, run only after P1) | approve |
| V-4 | O-2: store P1 per-row feature vectors so that the P2 overlap can later be quantified without reopening the file | store; quantify only on approval |
| V-5 | O-3: the cross-day S1 condition | do not include |
| V-6 | Approve P3 (synthetic only, Argus 3.0.8.2, design above) | approve |
| V-7 | Execution order P3 → P1 → P2 | approve |

## Dependencies and total effort

**Dependencies:**
- **P1:** approval; the script and tests; the laptop with the pinned model files.
- **P2:** P1 committed; the raw files on the laptop (present: `UNSW-NB15_1..4.csv`, `NUSW-NB15_features.csv`); the frozen `best_params`.
- **P3:** Argus and Scapy installable in the cloud workspace (checked: available). No UNSW-NB15 pcaps are needed.
- **The manuscript:** each study adds a results subsection and limitation updates, about 1–2 h each.

**Total effort:**

| | Estimate |
|---|---|
| Active work | about 15–20 h: implementation, audits and the three manuscript integrations |
| Machine time | about 2–3.5 h |

---

## Approval and prospective corrections (Nov 20, 2026, 04:11 approval; corrections written before any P2 or P3 data exists)

**Decisions:**
- V-1 P1 approved.
- V-2 no DEF-2 in P1.
- V-3 P2 approved on condition of correction C-P2.
- V-4 P1 stores per-row feature vectors with integrity hashes. The full row-level files are **not committed to Git**; only their hashes and the aggregate results are.
- V-5 no S1.
- V-6 P3 approved on condition of correction C-P3.
- V-7 order P3 → P1 → P2.

### C-P3. Corrections to P3 (supersede P3.3 where they differ)

**1. Base flows: 24 of the 48 factor combinations, fixed in advance.**

The factors are:
- protocol (TCP / UDP);
- source packet count (3 levels);
- payload (small / large);
- timing (regular / jittered);
- source TTL (254 / 62).

Coding each two-level factor as 0/1 (TCP 0, UDP 1; small 0, large 1; regular 0, jittered 1; TTL 254 0, TTL 62 1), the subset keeps every combination with **protocol + payload + timing + TTL ≡ 0 (mod 2)**, at all three packet counts.

This is a half fraction of the 2⁴ part, crossed with the 3-level factor: 8 × 3 = 24 flows. Each two-level factor appears 12 times at each level, every pair of two-level factors appears 6 times in each of its 4 combinations, and each packet count appears 8 times. The list is generated by code, written to `base_flows.json` and hashed before any pcap is created.

**2. Exact flow construction.** These levels replace the earlier 4/10/40.

**Source packet totals (spkts, as written to the pcap): 10, 20 or 40.**
- **TCP:** 4 control packets from the source (SYN, handshake ACK, FIN-ACK, final ACK) plus 6, 16 or 36 data packets.
- **UDP:** 10, 20 or 40 data datagrams.

**Payload per source data packet:** small = 100 bytes, large = 1,000 bytes. Control packets carry no payload.

**Destination:**
- one 200-byte data packet 2 ms after every second source data packet (⌈k/2⌉ packets for k source data packets);
- for TCP, additionally SYN-ACK and FIN-ACK.

**Timing:**
- Source data packets are sent every 10 ms (regular), or with gaps drawn uniformly from [5, 15] ms using `numpy.random.default_rng(9300 + flow index)` (jittered).
- TCP handshake: SYN at t₀, SYN-ACK at +20 ms, ACK at +25 ms. The first data packet follows 10 ms later.
- TCP teardown: the source FIN-ACK 10 ms after the last data packet, the destination FIN-ACK 2 ms later, the final source ACK 2 ms after that.

**Framing:** Ethernet II, IPv4 without options, TCP without options, UDP.

**Addressing:** private addresses 10.0.0.1 → 10.0.1.1, with a distinct source port per flow. Each base and edited flow goes in its own pcap.

**3. The nine edit scenarios** (24 × 9 = 216 edited flows, plus 24 base flows = 240 pcaps):

| ID | Edit | Packet-level realization |
|---|---|---|
| B1, B5, B10, B25 | sbytes +1%, +5%, +10%, +25% | payload padding of the source data packets |
| P10a, P25a | spkts +10%, +25%, appended | minimal packets appended after the last source data packet at the regular 10 ms gap. Teardown and later packets shift by the same amount, so dur grows |
| P10i, P25i | spkts +10%, +25%, inserted | minimal packets placed at the midpoints of existing source data-packet gaps: middle gap first, then alternating outward, one per gap. dur is unchanged |
| C10 | sbytes +10% and spkts +10% | minimal packets inserted as in P10i, plus padding |

**Rounding (the same rule as the `physical_v1` lattice):**
- target value = Python `round(base × (1 + r))`, where Python rounds halves to even;
- the change Δ = target − base must be ≥ 1;
- with spkts ∈ {10, 20, 40} every edit has Δ ≥ 1. spkts +25% from 10 rounds 12.5 to 12 (+20%), and the achieved change is reported.

**Padding:**
- Δsbytes is spread over the source **data** packets: ⌊Δ/k⌋ bytes each, plus 1 byte for the first Δ mod k packets.
- No packet may exceed 1,500 bytes at IP level. The largest padded case is a large payload at +25%: about 1,000 + 290 bytes, well under the limit.

**Minimal packets:**
- TCP: a pure ACK with correct sequence and acknowledgement numbers and no payload;
- UDP: a datagram with an empty payload.

**C10:**
- the packets are added first;
- the padding is max(0, Δsbytes_target − bytes added by those packets, as counted by Argus);
- the target is therefore the `physical_v1` candidate (round(1.1·sbytes), round(1.1·spkts)).

**4. Argus byte accounting (a measurement convention, not a model choice):**
- `sbytes` and `dbytes` are Argus's `SrcBytes` and `DstBytes`; `smean` is its `sMeanPktSz` (UNSW-NB15 raw `smeansz`).
- Argus's application-byte count is recorded as well.
- Whether `SrcBytes` counts the Ethernet header (frame bytes) or starts at the IP header is decided **once, on a separate smoke pcap that is not one of the 24 base flows**. That pcap is compared with the summed frame lengths and IP lengths, and the answer is frozen in the run manifest before the 240 pcaps are generated.
- "Bytes added by a minimal packet" uses that convention.

**5. Predictions and comparison:**
- The prediction for every edited flow is the `physical_v1` candidate. It is built by setting `sbytes`/`spkts` to their targets on the **Argus-measured base flow** and calling the repo's unchanged `repair()`. An spkts edit therefore predicts unchanged `sbytes`, unchanged `dur`, recomputed `smean`, `rate` and `sload`, and unchanged `sinpkt`/`sjit`.
- `rate`, which has no Argus field, is computed on the measured flow with the dataset formula (spkts + dpkts − 1)/dur.
- `sload` is Argus's `SrcLoad`; `sinpkt`, `sjit`, `tcprtt`, `synack` and `ackdat` are its `SIntPkt`, `SrcJitter`, `TcpRtt`, `SynAck` and `AckDat`. If Argus 3.0.8.2 names a field differently, the mapping is fixed after the smoke check, before data generation, and recorded.

**Agreement:**
- integers must be equal;
- `smean` is compared after rounding, as in the dataset;
- real values must agree within max(10⁻⁶·|measured|, 0.5·10⁻⁶), with Argus asked for 6 decimals.

**Formula check on the base flows (B0):** the base flows are also checked against the repair formulas, so that a disagreement already present before any edit is not counted as an edit effect.

**The repair formulas are not changed or fitted** in response to any observed result. A mismatch is a finding.

**6. Endpoints:**
- per feature and edit type, the number of edited flows (of 24) whose measurement agrees with the prediction;
- for unverified features, the number and size of the changes;
- the base-flow formula agreement;
- the frozen byte-accounting convention.

**7. Argus configuration** (fixed before generation; recorded with the exact command lines):
- `argus` reads each pcap offline, with jitter, TCP performance and packet-size metrics enabled and a status interval longer than any flow, so that each flow gives one record;
- `ra` prints the fields with 6 decimals.

Equivalent flag names for 3.0.8.2 are confirmed in the smoke check and frozen.

### C-P2. Correction to P2 (supersedes P2.2 sampling and P2.3 condition R where they differ)

The 80%-of-time-span cutoff only decides **which** records are eligible for each block. Block sizes are fixed by row counts and do not depend on where the cut falls.

**Order of steps, all frozen before any model is fitted:**
1. **Clean and map** the Feb 18 records (P2.2), and check the mapping.
2. **Remove** label-conflicting duplicate groups, using the 42-feature vector as the group key.
3. **Cut** at the time point t_c = start + 0.8 × (end − start) of the Feb 18 span: records with `Stime` < t_c go to the eligible earlier set E; the rest go to the eligible later set L.
4. **Remove from L** every record whose vector occurs in E, and report the count.
5. **Target sizes:** n_E = 140,272 training rows and n_L = 35,069 test rows. This is 80/20 of 175,341 by rows, the WS1a split sizes. Both use the official training partition's normal share of 31.9%: 44,767 normal and 95,505 attack in E, and 11,192 normal and 23,877 attack in L. The attack categories in each block are sampled in proportion to that block's own eligible attack mix.
6. **Feasibility rule** (counts only, no modelling): if L, after step 4, has fewer attacks or normals than step 5 needs, then:
   - n_L becomes the largest size that keeps the 31.9% normal share;
   - n_E = 4 × n_L;
   - every count is recorded and frozen before any fit.

   The same applies to E.
7. **T sample** (seed 8201): stratified sampling without replacement within E and L to the step 5/6 sizes. Training: T_train (n_E); evaluation: T_test (n_L).
8. **Condition R** (grouped random comparison, matching T's training size and label counts exactly):
   - **Pool:** the T_train and T_test rows (n_E + n_L rows).
   - **Groups:** identical 42-feature vectors; groups have a single label after step 2.
   - **Selection, separately for normal and attack groups:** groups are shuffled (seed 8202) and added to R_train whole while the cumulative row count stays at or below that label's T_train count. Then the next group is cut: rows are drawn from it at random (seed 8203) to fill the remainder **exactly**, and that group's other rows are **discarded**, not placed in the test side. This keeps R_train's size and label counts identical to T_train's, and no vector appears on both sides.
   - **R_test:** every remaining whole group, then subsampled (seed 8204, stratified by label) to T_test's size and label counts. If fewer rows remain, all are used and the shortfall is reported.
   - **Reported, not matched:** R's attack-category composition differs from T's, because time changes it.
9. **Report before training:** the sizes, label counts and category counts of T_train, T_test, R_train and R_test; the number of cross-cut duplicates removed; the rows discarded in R. These are frozen in a manifest and committed. The modelling script refuses to run without this manifest.

**No step of this rule may be revisited after any model has been fitted.** T − R is reported descriptively, as in P2.3.
