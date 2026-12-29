# Public 160 · Branch count missed the expensive retries

[Issue #160](https://github.com/arathi-research/infer-engine/issues/160) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/b8c7c9182e5f20639d738653e8a5f5aaf220d78b) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52575773335)

**Retain.** Eight or more decisions preserved every eager solve but saved 69.7% on dispatch and cost up to 4.4% more on settlement. A 512-token cutoff lost one solve against the stronger settlement start. Neither is a general router.

## Frozen first calls

The development set is the same twelve repairs from [public 137](public-137.md), in both directions. Count Python if, conditional expression, for, while, comprehension clause and except nodes in the broken function. At eight or more, choose full first. The separate length rule chooses full at 512 short-prompt tokens. No names, project labels, answers or grades decide the first call. Eager takes the recorded full path with its public retry. Insured starts short and can pay for a fresh full call plus its retry. Charges include every attempt on the chosen path.

| Project | Start | Rule | Full first | Verified / 6 | Calls | Input | Output | Hidden only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | eager | 6 | 6 | 6 | 12452 | 997 | 0 |
| dispatch | S1 | insured | 0 | 6 | 6 | 2042 | 993 | 0 |
| dispatch | S1 | first_choice | 1 | 6 | 6 | 3777 | 1012 | 0 |
| dispatch | S1 | length | 0 | 6 | 6 | 2042 | 993 | 0 |
| dispatch | S2 | eager | 6 | 6 | 6 | 12452 | 992 | 0 |
| dispatch | S2 | insured | 0 | 6 | 6 | 2042 | 993 | 0 |
| dispatch | S2 | first_choice | 1 | 6 | 6 | 3777 | 1012 | 0 |
| dispatch | S2 | length | 0 | 6 | 6 | 2042 | 993 | 0 |
| settlement | S1 | eager | 6 | 3 | 9 | 34638 | 2723 | 0 |
| settlement | S1 | insured | 0 | 3 | 14 | 34380 | 4231 | 0 |
| settlement | S1 | first_choice | 3 | 3 | 12 | 36163 | 3469 | 0 |
| settlement | S1 | length | 5 | 3 | 10 | 35135 | 2953 | 0 |
| settlement | S2 | eager | 6 | 2 | 10 | 38593 | 2986 | 0 |
| settlement | S2 | insured | 0 | 3 | 15 | 38088 | 4494 | 0 |
| settlement | S2 | first_choice | 3 | 3 | 12 | 36173 | 3457 | 0 |
| settlement | S2 | length | 5 | 2 | 11 | 39100 | 3193 | 0 |

## Paired decisions

| Project | Start | Rule | Lost/gained vs S1 | Lost/gained vs S2 | Worst input saving | Changed vs eager | Changed vs insured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | first_choice | 0/0 | 0/0 | 69.7% | 1 | 1 |
| dispatch | S1 | length | 0/0 | 0/0 | 83.6% | 2 | 0 |
| dispatch | S2 | first_choice | 0/0 | 0/0 | 69.7% | 2 | 1 |
| dispatch | S2 | length | 0/0 | 0/0 | 83.6% | 3 | 0 |
| settlement | S1 | first_choice | 0/0 | 0/1 | -4.4% | 0 | 2 |
| settlement | S1 | length | 0/0 | 0/1 | -1.4% | 0 | 2 |
| settlement | S2 | first_choice | 0/0 | 0/1 | -4.4% | 2 | 1 |
| settlement | S2 | length | 1/0 | 0/0 | -12.9% | 1 | 2 |

Loss and gain refer to **identities**, not a difference in totals. The last two columns count changed final answer digests against the corresponding start. Branch count and length disagree on one dispatch task and two settlement tasks per start. This changes one dispatch answer on each start and zero then one settlement answer. For settlement both methods can spend more than the cheaper eager start, missing the 25% saving required against **both**. A cheap short attempt still buys little when the full retry is common. Test whether the missing definitions can be identified before sending the request instead.

This is untimed historical replay. It adds no workers, new model outputs, or independent test projects; the original inbound warning still excludes rates. No routing or serving change.

## Reproduction

Run [`deep256_first_choice.study`](../../../research/qwen4/deep256_first_choice.py) on the original private directory for [public 137](public-137.md). Reopen the pinned receipts, not an inferred schedule or new run. The focused local checks passed (15 tests); portable CI also passed on the measured revision.

- Public 137 plan SHA-256: `88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c`
- Public 137 journal SHA-256: `a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a`
- Public 137 evidence SHA-256: `76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93`
- Aggregate SHA-256: `23c9a2ecd6a79e583ddc14a7dfbafd784bc03dc0d1d2256edc2f0cfab5417bd9`
