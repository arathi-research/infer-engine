# Public epoch 5 · Reasoning only after failed writers

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Keep the original three policy views, two fresh workers, exact task order, checker gates and 480 s ceiling including 180 s for recovery. The primary metric is verified repairs per elapsed panel hour, with writer, tool and one retry sweep charged once. Require matched off controls and consistent gains on both workers. Separately flag quality only for at least two additional verified tasks, no losses and at least 85% of the faster control rate. No retry of a partial bracket or deployment.

## Original offline screen

**Blocked, offline evidence only.** [Issue #5](https://github.com/arathi-research/infer-engine/issues/5) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/c8f5e6c1b361c008700fef39a1e523350f8a094b). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

The proposed pair of independent solo workers each shares one 22-task off writer set and one tool across three policy views. Only primary failures receive off / low / off retries, starting from the original function, with a sealed parent digest and ordered roster. The four independent holdouts affect verified solves, never feedback. The six transfer tasks use neutral feedback. Each view charges the writers, tool and one complete sweep, including actual grading.

The installed tokenizer and template rendered all 166 possible feedback pairs (160 original-task variants, six transfer variants). Low and off yielded distinct renders for every pair: 223–648 and 224–649 prompt tokens respectively. Both retain a 768-token output limit and a 128-token reasoning closure trigger, not a hard hidden-token cap. Only low removes the off-template flag. A different render is not proof of effective reasoning: live evidence must include nonempty, accounted reasoning on low, none on off, identical native reuse, and matched off controls on both workers.

Admission uses 16 s for release, 75 s per worker based on the earlier expanded coding controls and an additional 120 s for independent grading. The 286 s minimum fits the 300 s work ceiling on paper; no evidence here validates live runtime or output quality.

## Verification

Portable: 234 passed. Integrated host discovery: 295 passed, both five-case root checks passed and offline profiler preflight passed. Checked roster sealing, degraded or missing reasoning counts, hidden output, cache mismatch, reordered parents and checker deadlines. Private offline receipt SHA-256: `30b0ad8156c3ebc76a4fdc37de6a6b68a65a4dd8244917b50117d497dcc800e6`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
