# Public epoch 8 · Two 128K coding slots

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Compare serial / concurrent / serial on three fresh workers with the identical two-slot recipe. Each arm requires an authenticated busy-slot observation and two correct keyed answers before timing 12 fixed pairs. Compare verified repairs/hour against the faster control with 10,000 paired whole-wave draws, including checks and both tools. Require at least 5% gain beyond drift, lower bound above one, no lost solves, matching control verdicts and at most 3% p95 verdict regression. Keep the 379 s minimum, 420 s work allowance and 180 s recovery reserve. A short-panel pass cannot establish 128K retrieval or sustained concurrency.

## Original offline screen

**Blocked, offline evidence only.** [Issue #8](https://github.com/arathi-research/infer-engine/issues/8) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/6eeebf2c5c84dd07379d42a072105f852f81edca). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

Both the installed and public pickers produced the same complete private two-slot recipe. Preflight found the expected staged Q4_0 directory, distinct from the solo draft. All four files were hashed. The closed command mapping selects `--batch 2`, 131,072 tokens per slot, K8V4 with 16,384 resident KV, batch MTP4, minimum p 0.5, 13 pool workers, automatic prefix handling and 2,048 MiB reserve. No fusion override. The binary supports the 1,024-token conversation-cache threshold. Eight parked entries share 12 GiB; they are not eight active slots.

Twelve pairs preserve 22 writers and two distinct tools in separate waves. The independent diagnostic archives each render to 2,070 tokens. The owner requires both distinct keyed replies and one authenticated observation of IDs 0 and 1 busy entirely within the common stream interval, with matching owned clients before and after the GET. This is separate from timed request overlap. Missing a wave, releasing the next group early, changed tool responses or a higher than 3% p95 verdict regression cannot pass. A change to generated code is behavioral, not a lossless speedup.

A peak of three independent checks in one wave reserves 180 s. Add a 16 s handoff and three 61 s arms (startup, warm-up, diagnostic, coding, release): the conservative bracket requires 379 of 420 work seconds. An arithmetic fit does not override the stopped ledger. There was no active slot observation, cross-talk result or 128K retrieval test.

## Verification

258 portable tests and 24 targeted window, ownership and schedule tests passed. Checked vanished clients at either inventory, cancellation before connect, a partial GET intersection, cross-talk, release order, missing overlap and tool drift. Private offline receipt SHA-256: `5b3b95176749443ae753c7c906b55213ba2ae22863bad172efde4dfcd64228dd`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
