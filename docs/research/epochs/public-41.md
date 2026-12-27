# Public 41 · Where does minimum-one change the reply?

[Protocol #41](https://github.com/arathi-research/infer-engine/issues/41) · [Earlier rejection](public-39.md) · [Batch plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8108375693)

## Design

Replay the same rendered input with a fixed two-token continuation on four
fresh workers: A1, B1, B2, A2. Both policies use host hit planning at a
fixed 38/256 share. Only B enables minimum-one. Same Qwen4 35B-A3B IQ4_XS,
256K solo K8V4, adaptive MTP4, suffix lookup, 13 pool workers, 9,400 slots
and mapped pinned complement as in #39. No prefix reuse or grading.

Separate the actual choices before substitution from the forced output.
Compare the printed top-two margins, probabilities and top choices at
27 short-prompt positions, the final prompt token predicting the reply,
and the first forced reply token predicting end of turn. Exclude speculative
tails. Match every input position before comparing FP32 fingerprints of the
39 available post-layer outputs. Layer 39 is not tapped. A tap
is not an expert output, and a change there cannot by itself identify a
kernel bug. Count prompt assignments as planned; decode offloads come
from native counters, not a simulator.

The first attributed difference must precede repeat drift in both policies.
Two repeats are diagnostic controls, not a workload confidence interval.
A forced response is not a quality pass. No timing, throughput, context
qualification or deployment decision follows from this run.

## Result · retain stock

All four workers completed. Within each policy the 29 score records and
1,131 layer fingerprints matched exactly. All four across-policy contrasts
agreed: 1,038 layer cells and 28 score records differed. The first changed
position was **1** (first changed tap there: layer 9). In layer order the
first difference was already at layer 0, position 11. That falls in the
first group eligible for an extra offload (positions 6–11). Neither ordering
identifies a faulty kernel. All coordinates are zero-based.

| Native observation, per repeat | Integer A | Minimum-one B |
|---|---:|---:|
| Planned GPU miss entries in the 27-token prompt | 1 | 183 |
| Actual GPU miss entries in decode | 0 | 34 |
| Actual CPU miss entries in decode | 158 | 115 |
| Resident decode hits out of 1,600 | 1,442 | 1,451 |
| First reply token: top-two gap, nats | 9.527458 | 8.341518 |
| Next input: end-of-turn log probability, nats | −0.002179 | −0.827514 |
| Next input: top-two gap, nats | 6.129850 | 0.252777 |
| Would choose end of turn before forcing | Yes | No |

The prompt plan uses each policy's **own** routes. Applying minimum-one
instead to A's frozen routes predicts 188 entries, not the 183 on B's
trajectory. Do not equate moving work with removing it. Both sides had
three rejected speculative rows; none contributed to the score comparison.

The top choice changed at prompt positions 12, 19, 20 and 24. Both picked
the reference at position 27. At 28 the minimum-one workers preferred
something other than end of turn, consistent with the earlier longer reply.
This does not reconstruct #39's unrecorded text. Changing placement altered
the computation **before** free-running trajectories could diverge.
[The separate arithmetic probe](https://github.com/arathi-research/infer-engine/issues/42)
tests a possible mechanism, not the correctness of individual real activations.

## Reproduction and safety

[Source](https://github.com/arathi-research/infer-engine/commit/d7ae1b206c44ec63405e4a7fb5ad5d523b988678) ·
[Admission](https://github.com/arathi-research/infer-engine/issues/41#issuecomment-8108634900) ·
[Release](https://github.com/arathi-research/infer-engine/issues/41#issuecomment-8108700731) ·
[Offline replay](../../../research/qwen4/README.md)

Use `campaign` with the evidence and journal digests below against the
released private directory. It recomputes all six contrasts, checks worker
identities and counters and matches the sealed decision. The transient raw
dumps were removed. All ten-sample drains passed. Minimum free VRAM was
1,995 MiB and minimum available RAM 40.52 GiB. No worker swap, OOM or host
paging. Stock 256K serving and router restored; 142.587 s charged including
recovery, 1,643.786 s cumulative. No deployment.

| Binding | SHA-256 |
|---|---|
| Plan | `1696b98893d7936b80ccb19ced7f8ed67acac415e7d9d51dce2d2cf89c39cf39` |
| Evidence | `647c17dbef4d134bd35ba37e2369542b12ef0448c481654ae04720724b72e9f3` |
| Journal | `ae8f87cef5f3f61229f18a8cc692c04b59989245f5ebde807222d9635ace9148` |
| Replay | `0ac563bb1d91c7f866c6b456082e978294fa0be9e67e6cf9c19ceb31a94222f4` |
| Private proof | `bcd6b5c490dfe9809b975e4244cb9af04d9b221d75f1499464a86a167f7fd022` |
