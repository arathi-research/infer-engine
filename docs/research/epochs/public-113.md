# Public 113 · Short-first repairs with and without feedback

[Issue #113](https://github.com/arathi-research/infer-engine/issues/113) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/926a5d9103ed549fb7514da86566542737dc9ac0) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52435765356)

**Blocked.** One system-slice page-in during S1 release invalidated timing. The primary feedback route lost an eager fix. Fresh full fallback verified 24/24 task-starts versus 21/24 eager on 70.9% fewer input tokens; no deployment.

## Why no timing survived

The [reservation](https://github.com/arathi-research/infer-engine/issues/113#issuecomment-8172221832) ran once following a separate 60-second preflight. All 60 intervals reconciled with no page movement and stable worker identity, as in [public 112](public-112.md). The host guard nevertheless recorded **one 4,096-byte swap-in** in 152 samples, zero swap-out, zero OOM kills and no safety violations. It rejected the timing comparison on return. No decision file, rate, speed ranking or deployment. The reservation consumed 151.733 seconds of the 780-second cap including the return. The ticket is spent.

Nine phase scans plus eight gaps account for the entire observed delta. There was no movement inside any scan or either grading interval. The page appeared **after S1 grading and before S1 release completed**, between the fourth and fifth drain samples. In the top-level cut, the root and global counts agreed with all non-overlapping children in both directions. The system-services slice increased by one; the user slice containing the model and all other top-level slices together increased by zero. This identifies a coarse branch, **not a particular process or cause**. Worker churn during release does not establish process-level attribution. The timing rule includes shutdown and restoration; do not subtract this interval.

## Fixed experiment

Use the unchanged Qwen4 35B-A3B IQ4_XS solo worker, 262,144-token K8V4 context, draft length 4, minimum p 0.5, 13 pool workers, seed 173, 768 output tokens per coding request, no thinking, no prefix reuse and no checkpoints. Use two new processes. Reverse the task, first-writer and fallback order on the second start. Each start includes warm-up and a terminal tool control. Grade both fresh six-task domains from [public 105](public-105.md) in the isolated checker.

- **Eager** writes from full repository context and, on primary failure, revises with full context and its own feedback.
- **A** starts short and makes a fresh full request on failure. **B** (primary) revises in full context using only its own previous submission and public failure reason. **C** revises with the same feedback but stays short.
- The three alternatives share the observed short first attempt. On a primary failure, run all three fallback requests independently. Charge each policy only its first attempt and its own fallback through sandbox grading. No third attempt or feedback from a holdout, another policy, or the other start. A hidden-only failure stays unsolved.

A policy must preserve every eager verified task identity and save at least 25% of actual input tokens while raising verified repairs per hour by at least 10% against **both** eager controls, separately in both domains and on both starts. Require nonzero eager success and short-failure exposure. The [public 106](public-106.md) fixed-payload bound is not a cap on retries. Rates describe serial service through verdict, not multi-slot throughput or a forecast for arbitrary repositories.

## What the non-timing audit established

These are 12 distinct tasks run twice, not 24 independent problems. A route's totals count only its own attempts; summing across A/B/C would triple-count the shared short requests. `Verified` means both suites passed. Input and output counts come from reconciled native receipts, not an estimate of elapsed time.

| Route | Calls | Primary / 24 | Verified / 24 | Inputs | Outputs | Fewer inputs |
| --- | --- | --- | --- | --- | --- | --- |
| Eager | 26 | 23 | 21 | 66,317 | 4,627 | — |
| A | 27 | 24 | 24 | 19,302 | 4,723 | 70.9% |
| B | 27 | 23 | 23 | 20,076 | 4,792 | 69.7% |
| C | 27 | 22 | 22 | 11,649 | 4,770 | 82.4% |

| Panel | Start | Route | First verified | Retries | Retry verified | Final primary | Final verified | Inputs | Outputs | Lost vs S1 / S2 eager |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fulfillment | S1 | Eager | 3 | 2 | 1 | 5 | 4 | 27,280 | 1,938 | — |
| fulfillment | S1 | A | 4 | 2 | 2 | 6 | 6 | 9,682 | 1,841 | 0 / 0 |
| fulfillment | S1 | B | 4 | 2 | 2 | 6 | 6 | 10,201 | 1,883 | 0 / 0 |
| fulfillment | S1 | C | 4 | 2 | 1 | 5 | 5 | 4,583 | 1,876 | 1 / 1 |
| fulfillment | S2 | Eager | 5 | 0 | 0 | 6 | 5 | 19,963 | 1,427 | — |
| fulfillment | S2 | A | 5 | 1 | 1 | 6 | 6 | 6,374 | 1,620 | 0 / 0 |
| fulfillment | S2 | B | 5 | 1 | 0 | 5 | 5 | 6,629 | 1,647 | 1 / 1 |
| fulfillment | S2 | C | 5 | 1 | 0 | 5 | 5 | 3,820 | 1,632 | 1 / 1 |
| metering | S1 | Eager | 6 | 0 | 0 | 6 | 6 | 9,537 | 631 | — |
| metering | S1 | A | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |
| metering | S1 | B | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |
| metering | S1 | C | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |
| metering | S2 | Eager | 6 | 0 | 0 | 6 | 6 | 9,537 | 631 | — |
| metering | S2 | A | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |
| metering | S2 | B | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |
| metering | S2 | C | 6 | 0 | 0 | 6 | 6 | 1,623 | 631 | 0 / 0 |

- **B was primary.** In fulfillment S2 it lost a task solved by both eager controls. Its five verified tasks did not match the five-task S2 eager set. C lost an eager fix in each start. On both eager starts one primary pass failed the independent suite.
- **A is a lead, not a promotion.** All three short primary failures on fulfillment recovered with a fresh full request. That is very little fallback exposure. In metering all six tasks passed immediately on both starts, so there is no evidence comparing fallback behavior in that domain. A previously lost an eager fix on a different panel in [public 97](public-97.md). Repeat on more difficult independent tasks, keeping known lost cases in a separate regression set.
- Input savings did not carry over to generated tokens. All short-first routes emitted more output than eager across these observations. No conversion to tokens per second or fixes per hour is authorized.

## Native exposure and handback

| Start | Graded calls | Expert slots | Suffix offers | Draft accepted / offered | Samples | Min VRAM MiB | Min RAM GiB | Peak worker GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 32 | 9398 | 3387 | 4619 / 5163 | 100 | 1950 | 41.63 | 15.76 |
| S2 | 27 | 9398 | 2363 | 3716 / 4256 | 83 | 1952 | 41.78 | 15.70 |

Both starts loaded 190 packed Q8_0 matrices and used both draft sources in the graded calls. The table excludes warm-up and terminal tool requests from draft counts. Both controls were present in each start. The private workers had 191 cgroup samples in total, passed their worker guards and drained. Stock and router returned under new invocations. The two collectors have a sealed **return-only** receipt, not a normal full-duration pause attestation. [Independent release check](https://github.com/arathi-research/infer-engine/issues/113#issuecomment-8172284825) verified both authenticated model lists, the original preset and idle slot, one GPU worker, all seven services, the released lane and no active trial units.

## Diagnostic boundary

The [post-run analysis](https://github.com/arathi-research/infer-engine/commit/495b723986fe3ffc7e09f9fcc639dd2d9c2ead58) is separate from the measured revision. It does not modify the scorer, grant, phase collection, launch policy, admission, live guard or deployment. The [rejection-only reader](../../../research/qwen4/deep256_revision_diagnostic.py) checks the restored journal, bounded warning, stock and worker release, native evidence, and collector generations. It cannot produce a timing decision. [Task counts](../../../research/qwen4/deep256_revision_counts.py) use the same validated request sequence without calling the rate scorer. [Attribution](../../../research/qwen4/deep256_revision_phases.py) reports only reconciled groups. An independent tally agreed on all 16 route groups and all 24 directed loss counts. The diagnostic rejected altered journal and plan digests.

## Reproduction

To reproduce the **offline diagnostic** from this PR, call `deep256_revision_diagnostic.diagnostic(source, journal_sha256=JOURNAL, plan_sha256=PLAN)` with the private capture and the hashes below. Serialize sorted two-space JSON with a final newline. The original controller's `replay` is for clean returns only; this journal is ineligible. Do not rerun the spent ticket.

### Collection protocol for a separately authorized replication

Use the isolated `deep256_campaign_revision.py` entry point from `research/qwen4`. This is a research path, **not** an endpoint benchmark or an installation. It will interrupt the production worker if a new exclusive reservation reaches handoff. Require explicit access to the private stock installation, the previous #95 handback, sealed grader and the same boot, idle GPU lane, operator and router. Announce the interruption and wait for an idle service. Check the original profile and 60 seconds of movement-free host counters before admitting a comparison. Never reset a reservation, change the swap guard, or treat a blocked comparison as a pass.

1. `build RUN` takes a new private issue-113 directory. It authenticates the rejected but restored predecessor and runs the fresh grader controls; no binary is compiled. Record the returned build hash. Obtain the stock-owner digest independently from the verified running worker.
2. `freeze RUN --build-sha256 BUILD --owner-sha256 OWNER` issues the sole ticket and seals the inspected clean branch, stock recipe, tokenization and graders. Confirm the plan digest independently before execution. Use `execute RUN --plan-sha256 PLAN` at most once. The limit is 780 seconds including a 180-second recovery reserve. The controller admits no other workload during this measurement.
3. A completed clean return supports `replay RUN --journal-sha256 JOURNAL --evidence-sha256 EVIDENCE` against the same source revision. A measurement with a rejected journal is not replayable as a decision. Confirm return of the original preset, idle single slot, both APIs, router, collectors and a released lane separately in either case. Publish aggregates only.


 Before measurement: 98 targeted portable and 35 host controller checks passed, and the 72 isolated grader controls reproduced. After the diagnostic changes: 109 focused portable checks, 35 controller checks and the cumulative 795-test portable workflow passed locally. These counts overlap.

- Canonical plan SHA-256: `956af702649c6963bffbf0462d283847f7fed4483afa8d4cad8c5293a4d13bc0`
- Prepared controls SHA-256: `91eceb62d39e18ab6d8c5ad4c1c8d85dad45ad38f9e238d6e4c35a1a61d63cd6`
- Registered control plan SHA-256: `3249b70129d66fcc1a0a10b83d6639be3a347fac7dc62675a37ae8e1048cb3e9`
- Stock image SHA-256: `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3`
- Reservation journal SHA-256: `1ea6009a8bbb95acaee9606d1e4a84464c828b26eac5160822a6cc09ea59f0c0`
- Preflight SHA-256: `081f099b5e4bad077a4e23f7d05bf65144bcdd271fa94cb5fdcf1f66df0675cc`
- Phase evidence SHA-256: `3658674357ac934f333209822103fd29ea1f2764a375c8961696d80b5686466e`
- Diagnostic evidence SHA-256: `dff50496e5a39a90648daa2f6b06ea26c26af8a7f81c3d28f95b50f3b45c6244`
- Aggregate SHA-256: `817911abc2908c50ffcbb44dbdbcf83ff542c2e58de2dde36151522d8c679c95`
