# Public 140 · Cold cost requires matched work

[Issue #140](https://github.com/arathi-research/infer-engine/issues/140) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/63943070936d93faeb504f5dac1e5066e791b1d5) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52558917594)

**Blocked.** All four arena–stock pairs were ineligible. Identical writer inputs did not preserve the generated work, draft exposure, solve set or expert-cache capacity. No defensible repeat count is available.

## Cold versus recurring work

Reopen all four [public 138](public-138.md) workers, each with a separate cold load, one warm reply, 22 graded writers and the terminal tool. For a valid stationary experiment charge startup and warm-up once, then mixed-panel wall time including the tool once per repeat. Do not double-count the tool, add worker recovery, or infer end-to-end time from native decode counters. For each B against each A, require authorized timing, exact request, answer, grade, token and draft parity including bookends, identical suffix exposure, and a positive common verified denominator.

## What the actual pairs permit

| Pair | Inputs Δ | Generated Δ | Offered Δ | Accepted Δ | Suffix offered Δ | Slots Δ | Draft rows Δ | Lost | Gained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 vs A1 | 0 | +99 | +741 | +550 | +1,490 | -19 | 23 | 1 | 2 |
| B1 vs A2 | 0 | +113 | +664 | +478 | +650 | -19 | 23 | 1 | 2 |
| B2 vs A1 | 0 | +105 | +749 | +558 | +1,532 | -19 | 23 | 1 | 3 |
| B2 vs A2 | 0 | +119 | +672 | +486 | +692 | -19 | 23 | 1 | 3 |

Deltas are candidate minus control. Inputs, generated tokens and draft totals cover the 22 writers. Draft rows Δ counts requests with changed native offer or acceptance counts including both bookends. Lost and gained are by repair identity. Each pair failed **three** checks independently: the source did not authorize timing, answer/work parity failed and draft exposure differed. All four candidates-versus-controls comparisons lost an existing verified task. The unchanged prompt bill is insufficient to identify a cold-cost advantage.

## Decision

For an eligible pair, the first strictly cheaper whole repeat must satisfy `repeats × (stock recurring − arena recurring) > arena cold − stock cold`. A tie fails. Even a first-batch win may vanish when recurring cost is higher. The registered comparison needs a strict win at four repeats in every crossing. **Zero of four pairs were eligible** for any of the 1, 4, 16, 64 or 256 projections. This is unknown payback, not infinite payback. No measured phase cost, inferred speedup, alternate timing path or deployment.

## Reproduction

Run [`deep256_arena_break_even.study`](../../../research/qwen4/deep256_arena_break_even.py) on the original private public 138 directory. The [input reader](../../../research/qwen4/deep256_dual_inputs.py) checks the source plan, journal and evidence against their frozen pins. This is an offline comparison, not another reservation. No timing is authorized. The focused local checks passed (22 tests); portable CI also passed on the measured revision.

- Source plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Source journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Source evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Aggregate SHA-256: `1bf0c7a56e45804606c78b908910fd5aabcb04275e6544c82eb2aa111351ee02`
