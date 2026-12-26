# Public epoch 9 · Four 128K coding slots

**Blocked, offline evidence only.** [Issue #9](https://github.com/arathi-research/infer-engine/issues/9) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/67991b426b679a469439d9012699003216e6487d). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

The installed and public configurations agree on four slots, 131,072 tokens each, K8V4 with 16,384 resident KV, automatic prefix handling, MTP4, batch MTP, minimum p 0.5, 13 pool workers and 2,304 MiB reserve. No fusion or draft substitution. All four staged Q4_0 file hashes match #8. The closed mapping selects `--batch 4` and a 1,024-token threshold. Eight parked entries share 12 GiB; they are not generation slots. Each of four independent, keyed diagnostic archives rendered to 2,070 tokens.

There is a second, independent blocker. Six fixed quartets have a peak of **five** checks: four primary verdicts and an independent holdout. The reserve is 300 s, not the 180 s for the two-slot waves. Handoff plus three nominal 61 s arms adds 199 s. **499 s exceeds the 420 s work allowance by 79 s.** This is an admission bound, not a measured runtime. The driver rejected that bound before constructing a window in the offline fault test. Do not remove holdouts, shorten the bracket or borrow recovery time to make it fit.

A valid observation requires four busy IDs throughout the single authenticated GET and distinct correct replies. Touching intervals, a three-slot downgrade or even one misplaced key invalidate the diagnostic. No active occupancy, sustained concurrency or near-full retrieval claim.

## Verification

260 portable tests and 35 targeted host, admission, client and width tests passed. Reconstructed both batch recipes without starting a worker; the two-slot allowance remains 379 s. Private offline receipt SHA-256: `3ac2fa8ba9ebb2155783db8b75a2cd7af9a08bdc0dad96652950a1ba1662d730`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
