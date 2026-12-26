# Public epoch 5 · Reasoning only after failed writers

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Keep the original three policy views, two fresh workers, exact task order, checker gates and 480 s ceiling including 180 s for recovery. The primary metric is verified repairs per elapsed panel hour, with writer, tool and one retry sweep charged once. Require matched off controls and consistent gains on both workers. Separately flag quality only for at least two additional verified tasks, no losses and at least 85% of the faster control rate. No retry of a partial bracket or deployment.

**Blocked: incomplete second control.** [Frozen source](https://github.com/arathi-research/infer-engine/commit/0d83b42306e933a6a57b0a2fcc4be8b5fe38b006) · [reservation](https://github.com/arathi-research/infer-engine/issues/5#issuecomment-8102883031) · [handback](https://github.com/arathi-research/infer-engine/issues/5#issuecomment-8102940774). The first fresh worker verified 10/16 original and 3/6 transfer writers. It passed the exact tool check, sealed nine primary failures and completed 23 retries. Its sixth final-control retry (`first-writer-latency`) generated all 768 tokens and failed terminal/text validation. The final control already differed on two of five answer hashes and one verdict. No second worker or replacement draw.

| Partial evidence | Verified | First token, s | Visible, s | Reply, s | Verdict, s | Native prefill / decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Writers | 13/22 | .205 / .239 | .205 / .239 | .799 / 1.278 | .916 / 1.361 | 2216 / 407 |
| Off A1 | 1/9 | .211 / .241 | .211 / .241 | .821 / 1.331 | .932 / 1.563 | 2315 / 416 |
| Low B | 6/9 | .208 / .241 | 1.007 / 1.030 | 1.599 / 2.149 | 1.737 / 2.417 | 1118 / 349 |
| Off A2, completed rows only | 2/5 | .191 / .210 | .191 / .210 | .695 / .873 | .906 / .991 | 2108 / 404 |

Latencies are median / nearest-rank p95, queue zero. Native rates divide summed native tokens by their respective engine times. These rows describe the interruption, not a policy comparison. Low used 1,265 reasoning tokens, off used none; all reported zero reuse. Both complete sweeps recovered `batch-completeness`; low also recovered `utf8-clipping`, `deferred-wall`, `subtree-deltas`, `picker-availability` and `assign_booths`. Incomplete controls preclude a verified-per-hour estimate, confidence interval, speed or quality decision.

The 64.01 s worker sampling interval averaged 9.01 CPU cores. Peak cgroup usage was 26,836 MiB; minimum available host memory 41,651 MiB and free VRAM 1,959 MiB. All 120 host samples were free of paging, with no worker swap or OOM. Ten clean release observations, router recovery and the original 256K recipe on a new idle generation were verified. Charged 119.38 s including recovery, 189.72 s cumulative. No deployment.

Verified against the 285 portable and 366 host tests, both five-case root checks and offline profiler check. Partial receipt digest (reservation, finish, observer and arm evidence hashes): `c9f21c71962159b3df1af7f8b9919235f76134669b6be1fa2282afc82ce8a3e5`.

## Original offline screen

**Blocked, offline evidence only.** [Issue #5](https://github.com/arathi-research/infer-engine/issues/5) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/c8f5e6c1b361c008700fef39a1e523350f8a094b). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

The proposed pair of independent solo workers each shares one 22-task off writer set and one tool across three policy views. Only primary failures receive off / low / off retries, starting from the original function, with a sealed parent digest and ordered roster. The four independent holdouts affect verified solves, never feedback. The six transfer tasks use neutral feedback. Each view charges the writers, tool and one complete sweep, including actual grading.

The installed tokenizer and template rendered all 166 possible feedback pairs (160 original-task variants, six transfer variants). Low and off yielded distinct renders for every pair: 223–648 and 224–649 prompt tokens respectively. Both retain a 768-token output limit and a 128-token reasoning closure trigger, not a hard hidden-token cap. Only low removes the off-template flag. A different render is not proof of effective reasoning: live evidence must include nonempty, accounted reasoning on low, none on off, identical native reuse, and matched off controls on both workers.

Admission uses 16 s for release, 75 s per worker based on the earlier expanded coding controls and an additional 120 s for independent grading. The 286 s minimum fits the 300 s work ceiling on paper; no evidence here validates live runtime or output quality.

## Verification

Portable: 234 passed. Integrated host discovery: 295 passed, both five-case root checks passed and offline profiler preflight passed. Checked roster sealing, degraded or missing reasoning counts, hidden output, cache mismatch, reordered parents and checker deadlines. Private offline receipt SHA-256: `30b0ad8156c3ebc76a4fdc37de6a6b68a65a4dd8244917b50117d497dcc800e6`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
