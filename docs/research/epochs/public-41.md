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
