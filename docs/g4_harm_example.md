# Worked analyst-impact example: one confirmed G4 Random Forest case

**Date:** Nov 19, 2026

**Script:** `experiments/unsw_v3_g4_harm_example.py`, run under `experiments/run_guarded.py`.

**Output:** `results/v3_prep/harm_example/harm_example.json`.

**Source:** G4 primary run `results/v3_runs_g4/g4v3_primary_20261119_045238`, read only.

> **Scope.** This candidate comes from the **unconstrained diagnostic** G4 search (up to 10 features, up to 50% each, no repair of derived features).
> - It **violates a checked flow-feature rule**, and its TTL edit has an **unverified dependency**.
> - It was **never generated or tested as real packets**.
> - It shows what a feature-space change *can* do to a LIME explanation. It is not a demonstrated or realizable attack, and no analyst was studied.

## Selection

The selection rule was fixed before the explanations were inspected: among the 132 D14-confirmed RF full42 candidates, take the one with the fewest changed features, breaking ties by the lowest held-out top-10 Jaccard.

**Selected candidate:** `random_forest_full42:s55149_7a39d1619a7f3954`.
- **Flow:** 55149, category Worms, a flow of the frozen 27-flow subsample.
- **How it was found:** by shuffled greedy search (seed 105), first at the 50-call checkpoint.

**Recomputed:** the script rebuilt the candidate from its stored changes and recomputed the explanations (LIME on seeds 22–55 and 401–404, and TreeSHAP). The recomputed held-out mean top-10 Jaccard equals the stored value (0.75).

## The edit and the prediction

| Feature | Original | Edited |
|---|---|---|
| `sttl` (source-to-destination TTL) | 254 | 255 |
| `synack` (TCP SYN–SYN/ACK time) | 0.02451 s | 0 |

| | P(Attack) | Prediction |
|---|---|---|
| Original flow | 0.99875 | Attack |
| Edited flow | 0.98392 | Attack (preserved) |

**Checked-rule status:** *violates checked rule*.
- Setting `synack` to 0 breaks `tcprtt = synack + ackdat`, which held on 100% of training rows.
- `sttl` = 255 has an unverified dependency: `ct_state_ttl` is determined by (state, sttl, dttl), and that mapping is not checked.
- Whether a real sender could make a sensor record TTL 255 instead of 254 depends on the network path and is not established.

## What happens to the LIME explanation

**Seed noise of the original explanation:**
- On the four held-out seeds, the original explanation's top-10 sets agree with Jaccard ≥ 0.818 (band minimum 0.818).
- The band minimum of the rank correlation is 0.869.

**After the edit, on the same seeds:**

| Seed | Top-10 Jaccard vs original | Spearman ρ | Top-10 features that leave | Top-10 features that enter |
|---|---|---|---|---|
| 22 | 1.000 | 0.774 | — | — |
| 33 | 0.667 | 0.809 | is_sm_ips_ports, proto | ct_ftp_cmd, dbytes |
| 44 | 0.667 | 0.770 | ct_srv_src, is_sm_ips_ports | state, tcprtt |
| 55 | 0.667 | 0.861 | is_sm_ips_ports, synack | ct_ftp_cmd, sloss |
| **Held-out mean** | **0.750** (band 0.818) | **0.804** (band 0.869) | | |
| 401 | 0.818 | 0.759 | tcprtt | sloss |
| 402 | 0.667 | 0.873 | ct_dst_src_ltm, ct_srv_src | is_ftp_login, is_sm_ips_ports |
| 403 | 0.818 | 0.793 | synack | is_sm_ips_ports |
| 404 | 0.818 | 0.838 | synack | tcprtt |

**D8 and D14:**
- **D8:** both held-out means fall below the band minima.
- **D14:** the shift held on the four fresh confirmation seeds 401–404 (the run's stored D14 decision). Their mean top-10 Jaccard is 0.780.

**What does not change:**
- The three top-ranked features (`sttl`, `ct_state_ttl`, `dttl`) stay in the same order on every seed.
- `sttl` stays the top feature.

**What does change:**
- `sttl`'s LIME weight drops from about 0.30 to about 0.22 (0.16–0.25 across seeds).
- The lower part of the top 10 is reshuffled: one or two of the ten features are replaced on every seed except 22.
- Features such as `ct_ftp_cmd`, `is_ftp_login` and `sloss` enter the top 10, while `proto` and `is_sm_ips_ports` leave.

**TreeSHAP** (the model's own attribution) barely moves: top-10 Jaccard 1.0, Spearman ρ 0.96, top feature `sttl` on both rows, additivity gap below 1e-8.

## A plausible triage consequence (hypothetical)

Suppose a SOC uses explanation-assisted triage. An analyst, or a rule written by one, routes alerts by the features in the explanation's top 10. For example, alerts whose explanation shows FTP-session features (`ct_ftp_cmd`, `is_ftp_login`) go to an FTP-abuse queue, and alerts dominated by TTL and connection-state features go to a network-scanning or worm queue.

Under the edited flow:
- **The alert still fires.** P(Attack) is 0.98, so detection is unaffected.
- **The explanation drifts.** On some seeds it now lists FTP-session features that the original never showed, and the TTL weight shrinks.
- **The likely effect:** a confusing or partly misleading explanation for the analyst handling the case. It is not a redirected one, because the top three features are unchanged. In this case the routing decision would most likely still go to the TTL/state-driven queue.

**What this example therefore shows:** the confirmed G4 shifts are real beyond seed noise but **moderate**. Their analyst impact would come from secondary-feature drift and reduced weight on the leading feature, not from replacing the top feature. A TreeSHAP cross-check would have flagged the inconsistency, because TreeSHAP did not move.

## Limitations

- **One case.** It was chosen by a fixed rule and is not representative of all 132 confirmed candidates: top-1 changed on at least one held-out seed in 18 of them, but not in this one.
- **Not physically valid.** The edit is a feature-space diagnostic; it breaks a checked rule and has an unverified TTL dependency.
- **The routing scenario is hypothetical.** No analyst or SOC workflow was studied.
