# Public 105 · Calibrating independent checks on fresh repository repairs

[Issue #105](https://github.com/arathi-research/infer-engine/issues/105) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/267c021dacf388cec9ed6b99c73833b85755c9cb) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52431852086)

**Retain.** Primary checks accepted 12 of 24 known-wrong submissions. Requiring both suites rejected all 24 while accepting all 12 reference repairs. Use the independent checks for scoring, never for retry decisions.

## Validate the grader before the model

Freeze two new six-task domains: [fulfillment](../../../research/qwen4/deep256_fresh_fulfillment.py) and [metering](../../../research/qwen4/deep256_fresh_metering.py). Bind source files, task order, contracts, candidates and both sets of cases before grading. Every task has at least four primary and three disjoint holdout inputs. Reject duplicate inputs, changed signatures and malformed controls before running a candidate.

Each task contributes three responses in the same format as a proposed function replacement: the reference solution, the original broken implementation, and a plausible partial repair. Run each against **both** suites independently through the existing isolated grader, even after a primary failure. A false accept is a known-wrong submission accepted by the selected rule; its denominator excludes the reference solutions.

| Panel | Primary cases | Holdout cases | Grade runs | Gold both | Broken rejected (primary) | Near misses rejected (primary → both) | False accepts (primary → both) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fulfillment | 30 | 18 | 36 | 6/6 | 6/6 | 0 → 6 of 6 | 6 → 0 of 12 |
| metering | 25 | 18 | 36 | 6/6 | 6/6 | 0 → 6 of 6 | 6 → 0 of 12 |
| Both | 55 | 36 | 72 | 12/12 | 12/12 | 0 → 12 of 12 | 12 → 0 of 24 |

The combined false-accept rate on these controls fell from 50% to 0%. Each holdout suite alone still accepted one of the six originals in its panel. It supplements the primary checks; it does not replace them.

## Decision and limits

The grader passes the registered screen in both panels. A future short writer may retry only after a primary failure. A primary pass followed by a holdout failure is an unsolved task, not a hint. Do not expose the reference, mutants, private inputs or outputs in the repository prompt. This distinction matters for the lost-fix gate in [public 97](public-97.md).

These are deliberately chosen counterexamples. The perfect combined result does **not** estimate the error rate of independent checks on arbitrary code. No model generated these submissions, and no inference speed or task-solving gain was measured.

## Reproduction

From the pinned research directory run [`deep256_repair_power.study(Path.cwd())`](../../../research/qwen4/deep256_repair_power.py) with the isolated grader available. The aggregate uses sorted keys, two-space indentation, UTF-8 and a final newline. The focused local checks passed (10 tests); portable CI also passed on the measured revision.

- Control plan SHA-256: `3249b70129d66fcc1a0a10b83d6639be3a347fac7dc62675a37ae8e1048cb3e9`
- Fulfillment source SHA-256: `a3e477576aae072b657d1b31b671fe6e0ab12d36083bcce11c4211d69cea3773`
- Metering source SHA-256: `df3f13b4400f2da3c2284724c245d8a8b49ac0bc58eda457478ee91e37b9475d`
- Aggregate SHA-256: `ff509c6ed20de3a1e996ad328e8901619e886d850d7d10a84409d493d0d7ba13`
