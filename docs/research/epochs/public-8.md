# Public epoch 8 · Two 128K coding slots

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Compare serial / concurrent / serial on three fresh workers with the identical two-slot recipe. Each arm requires an authenticated busy-slot observation and two correct keyed answers before timing 12 fixed pairs. Compare verified repairs/hour against the faster control with 10,000 paired whole-wave draws, including checks and both tools. Require at least 5% gain beyond drift, lower bound above one, no lost solves, matching control verdicts and at most 3% p95 verdict regression. Keep the 379 s minimum, 420 s work allowance and 180 s recovery reserve. A short-panel pass cannot establish 128K retrieval or sustained concurrency.

**Blocked: the one authenticated sample saw no busy slots.** [Frozen source](https://github.com/arathi-research/infer-engine/commit/330040883d9f14b8b9964d19154eb0ad12330288) · [reservation](https://github.com/arathi-research/infer-engine/issues/8#issuecomment-8103262854) · [handback](https://github.com/arathi-research/infer-engine/issues/8#issuecomment-8103303479). The first worker attested two 131,072-token slots, the staged batch draft and the expected 1,024-token cache threshold. Warm-up passed. Both keyed client streams overlapped for 1.909 s. The single 0.764 ms status request fell wholly inside that interval, but neither ID was marked processing. The gate stopped before checking the two answers or timing any coding waves. No speed, solve, cross-talk, 128K retrieval or concurrency qualification.

The native trace recorded both slot copies and a batch verification window containing both IDs. This is diagnostic evidence, not the required independent observation. The measured harness waited 30 ms after POST. Strata can start in solo mode and report both slots idle until it transfers work to the batch scheduler. The trace contains a 601 ms initial prompt read. A sample inside both client lifetimes need not be inside both slot lifetimes.

**Post-run correction, not a second attempt.** Use the existing log observer to schedule the single authenticated GET after fresh native admissions of all but the last slot. Only the GET can establish busy IDs. Both inventories, the common request interval and exact keyed replies remain mandatory. A stale, duplicate or missing cue cannot earn a pass. This change has offline coverage, not live qualification.

During 12.50 s of worker sampling the processes averaged 1.09 CPU cores. Peak cgroup usage was 27,560 MiB; minimum free VRAM 2,129 MiB and available RAM 39,566 MiB. All 69 host samples were free of paging, with no worker swap or OOM. Verified ten clean drain samples, router restart and the idle stock 256K generation. Charged 68.26 s including recovery, 518.37 s cumulative. No deployment.

Partial receipt digest (reservation, finish, observer and arm evidence hashes): `8d9a7ecb519b5337757dc4c2833219a1b2f59ad0992892bb36754f9f5a58c7fb`. The measured source passed 289 portable and 56 focused tests including verdict drift, invalid siblings and partial overlap.

## Original offline screen

**Blocked, offline evidence only.** [Issue #8](https://github.com/arathi-research/infer-engine/issues/8) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/6eeebf2c5c84dd07379d42a072105f852f81edca). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

Both the installed and public pickers produced the same complete private two-slot recipe. Preflight found the expected staged Q4_0 directory, distinct from the solo draft. All four files were hashed. The closed command mapping selects `--batch 2`, 131,072 tokens per slot, K8V4 with 16,384 resident KV, batch MTP4, minimum p 0.5, 13 pool workers, automatic prefix handling and 2,048 MiB reserve. No fusion override. The binary supports the 1,024-token conversation-cache threshold. Eight parked entries share 12 GiB; they are not eight active slots.

Twelve pairs preserve 22 writers and two distinct tools in separate waves. The independent diagnostic archives each render to 2,070 tokens. The owner requires both distinct keyed replies and one authenticated observation of IDs 0 and 1 busy entirely within the common stream interval, with matching owned clients before and after the GET. This is separate from timed request overlap. Missing a wave, releasing the next group early, changed tool responses or a higher than 3% p95 verdict regression cannot pass. A change to generated code is behavioral, not a lossless speedup.

A peak of three independent checks in one wave reserves 180 s. Add a 16 s handoff and three 61 s arms (startup, warm-up, diagnostic, coding, release): the conservative bracket requires 379 of 420 work seconds. An arithmetic fit does not override the stopped ledger. There was no active slot observation, cross-talk result or 128K retrieval test.

## Verification

258 portable tests and 24 targeted window, ownership and schedule tests passed. Checked vanished clients at either inventory, cancellation before connect, a partial GET intersection, cross-talk, release order, missing overlap and tool drift. Private offline receipt SHA-256: `5b3b95176749443ae753c7c906b55213ba2ae22863bad172efde4dfcd64228dd`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
