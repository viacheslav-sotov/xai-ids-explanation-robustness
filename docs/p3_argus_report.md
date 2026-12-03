# P3: synthetic packet-level feature-consistency check with Argus — results

**Date:** Nov 20, 2026.

**Protocol:** `docs/validation_protocols_v1.md`, P3 with the prospective correction C-P3 (commit `9776c18`).

**Run:** `results/v3_validation/p3_argus/p3_20261120_101821/`

| Item | Details |
|---|---|
| Measurement | `run/measured.csv`, SHA-256 `a5899669…4a1e` |
| Comparison | `run/comparison.csv`, `run/summary.json` |
| Audit | `run/audit.json` |
| Byte-accounting smoke check | `smoke/smoke.json` |

**Code:** `experiments/unsw_p3_argus.py` (generation and Argus), `experiments/unsw_p3_argus_compare.py` (comparison with the unchanged `physical_v1` `repair()`), `experiments/unsw_p3_argus_audit.py`, `tests/test_p3_argus.py` (6 tests).

> **Scope.** These are **synthetic** packets only: 24 constructed base flows and 216 edited versions, read offline by Argus 3.0.8.2.
> - **No UNSW-NB15 packets were used.** UNSW-NB15's own Argus configuration and its additional feature algorithms are not reproduced.
> - **No realizability claim.** The check does not show that any E0, G1 or G4 candidate is realizable.
> - **What it can show:** whether the `physical_v1` repair formulas agree with Argus's own feature definitions when packets are padded or added.

## 1. Setup (as frozen in C-P3)

**Base flows:** 24 base flows, a balanced half fraction:
- TCP/UDP × spkts 10/20/40 × payload 100/1,000 bytes × regular/jittered timing × TTL 254/62;
- protocol + payload + timing + TTL even (mod 2).

**Edits:** nine per base flow.

| ID | Edit |
|---|---|
| B1, B5, B10, B25 | payload padding: sbytes +1/5/10/25% |
| P10a, P25a | minimal packets appended: spkts +10/25% |
| P10i, P25i | minimal packets inserted mid-flow |
| C10 | sbytes and spkts +10% jointly |

**Rounding:** as in the `physical_v1` lattice. spkts 10 at +25% rounds to 12 (+20%).

**Byte accounting (decided on two separate smoke flows before generation):** Argus `SrcBytes` counts **whole Ethernet frames**. The TCP smoke flow measured 1,140 bytes against 1,140 frame bytes and 1,000 IP bytes. A minimal added packet therefore adds 54 bytes (TCP) or 42 bytes (UDP).

**Prediction:**
- the `physical_v1` candidate, built on the Argus-measured base flow with the repository's unchanged `repair()` (module SHA-256 `2ad4e68e…`);
- `rate` uses the dataset formula (spkts + dpkts − 1)/dur on the measured values.

**Agreement:**
- integers exact, and `smean` after rounding;
- real values within max(10⁻⁶·|x|, 0.5·10⁻⁶).

## 2. Base flows (B0)

On all 24 Argus-measured base flows, the dataset formulas hold:

| Formula | Agreement |
|---|---|
| `smean = round(sbytes/spkts)` | 24/24 |
| Argus `Rate = (spkts + dpkts − 1)/dur` | 24/24 |
| `sload = (sbytes − smean)·8/dur` | 24/24 |
| `tcprtt = synack + ackdat` | 24/24 |

Every base flow's Argus packet and byte counts equal the construction.

## 3. Results by edit (agreement of prediction and Argus measurement, out of 24 flows each)

| Edit | sbytes | spkts | smean | rate | sload | dur | sinpkt | sjit | tcprtt, synack, ackdat, dpkts, dbytes, sttl |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 24 | 24 | 24 | 24 | **20** | 24 | 24 | 24 | 24 each |
| B5 | 24 | 24 | 24 | 24 | **14** | 24 | 24 | 24 | 24 each |
| B10 | 24 | 24 | 24 | 24 | 24 | 24 | 24 | 24 | 24 each |
| B25 | 24 | 24 | 24 | 24 | **12** | 24 | 24 | 24 | 24 each |
| P10a | **0** | 24 | **0** | **0** | **0** | **0** | 6 | 6 | 24 each |
| P25a | **0** | 24 | **0** | **0** | **0** | **0** | 6 | 6 | 24 each |
| P10i | **0** | 24 | **0** | 24 | **0** | 24 | **0** | **0** | 24 each |
| P25i | **0** | 24 | **0** | 24 | **0** | 24 | **0** | **0** | 24 each |
| C10 | 24 | 24 | 24 | 24 | 24 | 24 | **0** | **0** | 24 each |

### Byte edits (B): the repair agrees with Argus, apart from a small sload rounding difference

**What agrees:** padding the source payload changed exactly what `physical_v1` predicts (sbytes, smean, rate, dur), and left the timing, TCP and TTL fields unchanged.

**The sload disagreement:** sload disagreed in 26 of 96 byte edits, by at most 0.093% (relative).
- **When:** these are the cases where sbytes/spkts is not an integer.
- **Post-hoc explanation (descriptive only, no formula was changed):** Argus's `SrcLoad` equals (sbytes − ⌊sbytes/spkts⌋)·8/dur on all 240 flows, base and edited. The repair uses the dataset's rounded smean, and that version matches 190 of 240.
- **What it means:** the repair formula and Argus differ only when the mean packet size has a fractional part of at least 0.5. This is consistent with the formula's 99.975% (not 100%) support on the training data.

### Packet edits alone (P): not realizable as `physical_v1` describes them

`physical_v1` treats an spkts edit as leaving sbytes, dur and the timing features unchanged. Real added packets cannot do that.

**Every added packet adds bytes:** at least its headers.
- Measured sbytes rose by 0.4–4.7% at +10% packets and by 0.8–10.1% at +25%, while the prediction kept sbytes fixed.
- smean and sload therefore disagreed in all 96 packet edits: sload by 0.4–10.1% when packets were inserted, and by 4.8–19.7% when they were appended.

**Appended packets** (P10a, P25a):
- they lengthen the flow: dur grew by 8–40 ms at +10% and 18–100 ms at +25%;
- the predicted rate was therefore 8–21% too high;
- sinpkt and sjit changed in 18 of 24 flows. They were unchanged only for the 6 regular-timing UDP flows, where the appended packets follow the same 10 ms gap.

**Inserted packets** (P10i, P25i):
- they keep dur, so rate agreed (24/24);
- they always shortened the mean inter-packet time: sinpkt fell by a median of 0.97 ms at +10% and 2.08 ms at +25%;
- they changed jitter in all 24 flows.

### Joint edit (C10): consistent except for the timing features already labelled unverified

When the added packets are accompanied by enough padding to reach the candidate's sbytes:
- sbytes, spkts, smean, rate, sload and dur all agreed (24/24);
- only sinpkt (−9.3% to −10.0%) and sjit changed.

These are exactly the dependencies `physical_v1` already reports as unverified for every spkts edit.

## 4. What this means for the earlier results

**sbytes-only edits:** these are the only `physical_v1` candidates that can carry the status "consistent with checked rules". At Argus's feature level they behave as the repair assumes, apart from the ≤ 0.1% sload rounding difference above.

**spkts edits:**
- `physical_v1` never labelled them consistent; they always carried "unverified dependencies" because of sinpkt/sjit.
- P3 confirms those dependencies are real: inserted packets always change sinpkt and sjit, and appended packets change dur as well.
- P3 adds one point the policy did not record: an spkts edit without a matching sbytes increase is **not realizable at all**, because added packets add bytes.
- E0 counted no candidate as a success, so no reported result changes.
- Any future constrained policy should couple spkts to a minimum sbytes increase (one header per added packet). That would be a new, separately named policy.

**Nothing here bears on the G4 diagnostic candidates.** They edit TTL and many other features and were already labelled as violating checked rules.

## 5. Audit

**Independent re-derivation** (`experiments/unsw_p3_argus_audit.py`):
- **Predictions:** re-derived from the documented formulas with separate code: 0 differences from the `repair()` predictions in all 3,024 compared values.
- **Agreement flags:** recomputed, 0 differences.
- **Summary counts:** recounted, all equal.
- **Hashes:** measured.csv, comparison.csv and the manifest match.

**Determinism:** a complete re-run of the generation produced the same `measured.csv` (SHA-256 identical) and 240 of 240 identical pcaps.

**Tests:** the 6 tests pass on the laptop; the cloud skips the one that needs the training data. They cover the balanced subset, the rounding, the padding, the MTU limit, the insertion order and the prediction logic.

**Isolation:** no UNSW-NB15 record was used in generation or comparison. The comparison script imports the repository's constraint module, which loads the official **training** partition at import; it ran under the official-test guard.

## 6. Limitations

- **Synthetic flows only:** 24 flows, chosen by a fixed design, with simple, regular protocol behaviour. Real traffic has retransmissions, delayed ACKs, MTU and window effects, middleboxes and capture loss, none of which is represented.
- **One Argus version (3.0.8.2), with the flags frozen in the manifest.** UNSW-NB15 was produced with Argus and Bro-IDS under an unpublished configuration, plus 12 additional derived algorithms (for example the `ct_*` counters). Agreement with this Argus does not prove agreement with the dataset's pipeline.
- **No TTL path behaviour:** Argus reports the TTL written into the pcap. Nothing here bears on whether a sender could make a sensor observe 255 instead of 254.
- **Frame-based byte accounting** is a property of this Argus setup. It explains why a minimal added packet adds 54 or 42 bytes; on a different capture, Ethernet padding to 60 bytes could change those numbers.
- **Not tested:** a realization of an spkts-only edit that also removes payload bytes elsewhere. That is outside the frozen design.
