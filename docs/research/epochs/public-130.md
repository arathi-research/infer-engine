# Public 130 · Twelve harder coding repairs

[Issue #130](https://github.com/arathi-research/infer-engine/issues/130) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/2f41623ab4b9d76b38155b6a72ac83a04b45a64a) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52548264334)

**Retain.** The initial controls missed one authorization bug. After strengthening one primary input, all 12 broken functions failed public checks and all 12 near misses failed only the independent checks.

## Are the graders discriminating?

Six dispatch repairs cover assignments, lease ownership, routing, retry scheduling, batches and preemption. Six settlement repairs cover matching, effective dates, reserves, rounding, cascading rejections and journal reconstruction. Each reference, broken implementation and near miss was graded in isolation against four public and three disjoint independent cases. All checks had to pass their expected outcomes in both domains.

| Panel | Grades | Gold pass both | Broken caught by primary | Near misses caught by primary | Near misses caught by holdout | False accepts after both |
| --- | --- | --- | --- | --- | --- | --- |
| Initial, blocked | 72 | 12 | 11 | 0 | 12 | 1 |
| dispatch | 36 | 6 | 6 | 0 | 6 | 0 |
| settlement | 36 | 6 | 6 | 0 | 6 | 0 |
| Revised total | 72 | 12 | 12 | 0 | 12 | 0 |

The [first revision](https://github.com/arathi-research/infer-engine/commit/34e995bf2e5ef651efcc328d90758d62108a75af) passed [CI](https://github.com/arathi-research/infer-engine/actions/runs/52547834301) but failed the qualification: a later legitimate renewal could conceal a wrong-owner renewal. [Before requalification](https://github.com/arathi-research/infer-engine/issues/130#issuecomment-8189800274), the expiry test gained one final wrong-owner renewal with no change to the expected result, policies, independent checks or any function. The rejected run remains separate. Only the revised plan is eligible for the writer comparison.

Primary checks alone accepted 12 of 24 deliberately faulty implementations on the revised panel. Adding the independent checks rejected every one. These labelled controls test the grader, **not** the model's accuracy, and the near misses were designed to be hard for the primary checks. They do not estimate the error rate in future code. No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

At each linked revision, run [`deep256_hard_controls.study`](../../../research/qwen4/deep256_hard_controls.py) on its own Qwen research source directory, with the original quality sandbox. Serialize sorted JSON with two-space indentation and a trailing newline. The focused local checks passed (6 tests); portable CI also passed on the measured revision.

- Rejected aggregate SHA-256: `4bf6dd0d4e7f3c56e221cc015540980f8a93bcddda45bd1772394e86abe87df5`
- Rejected ordered plan SHA-256: `abf4b7b916df73540ee180e17036779ad536061768ea018fa2db371ea0d3db7f`
- Rejected dispatch source SHA-256: `94ecb68fefeda286e943c797816993c9d10084f77edac10132f3799dce5a84b7`
- Dispatch source SHA-256: `9fd3f6e98baa4b9456aa42b9386a0abfe0bb26878ee64b8b3302705a4f9442f7`
- Settlement source SHA-256: `57ab2caaf019944079647ee232ecff39e89b5a59dd271299aaefeb0850c22c9d`
- Ordered plan SHA-256: `d1f761398febd96e1fe7509c90fcf01b76d2e159863ac6d293a079d244a63887`
- Aggregate SHA-256: `ee67002a6a3dcec3cff162ea2be469a6b6e8e6eb3f159d610baea14b5c3190e7`
