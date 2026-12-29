# Public 170 · Seven dependency rescues and one silent miss

[Issue #170](https://github.com/arathi-research/infer-engine/issues/170) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/287efa5b4633974d4ed509ecf5006047b2c3f8d2) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52585190122)

**Retain.** Relative to no policy files, selection recovered all four direct repairs and three of four transitive repairs on both starts. Full context also solved the remaining transitive task. Only 2/12 shorter inputs yielded shorter output twice.

## Pristine answers on the same twelve tasks

| References | Start | Tasks | Generated | Local solved | Selected solved | Full solved | Selected silent | Local out | Selected out | Full out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | S1 | 4 | 12 | 0 | 4 | 4 | 0 | 276 | 274 | 276 |
| direct | S2 | 4 | 12 | 0 | 4 | 4 | 0 | 281 | 274 | 276 |
| local | S1 | 4 | 8 | 4 | 4 | 4 | 0 | 447 | 447 | 414 |
| local | S2 | 4 | 8 | 4 | 4 | 4 | 0 | 442 | 442 | 414 |
| transitive | S1 | 4 | 12 | 0 | 3 | 4 | 1 | 242 | 233 | 243 |
| transitive | S2 | 4 | 12 | 0 | 3 | 4 | 1 | 242 | 233 | 243 |
| all | S1 | 12 | 32 | 4 | 11 | 12 | 1 | 965 | 954 | 933 |
| all | S2 | 12 | 32 | 4 | 11 | 12 | 1 | 965 | 949 | 933 |

## One paired vote per task

| References | Pair | Distinct | Shared | Rescued | Regressed | New silent | Answers differ twice | Stable difference | Gained | Lost | Exact p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | local vs full | 4 | 0 | 0 | 4 | 0 | 4 | 3 | 0 | 4 | 0.125 |
| direct | selected vs full | 4 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | – |
| direct | selected vs local | 4 | 0 | 4 | 0 | 0 | 4 | 3 | 4 | 0 | 0.125 |
| local | local vs full | 4 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | – |
| local | selected vs full | 4 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | – |
| local | selected vs local | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – |
| transitive | local vs full | 4 | 0 | 0 | 4 | 0 | 4 | 4 | 0 | 4 | 0.125 |
| transitive | selected vs full | 4 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 1 | 1 |
| transitive | selected vs local | 4 | 0 | 3 | 0 | 1 | 4 | 4 | 3 | 0 | 0.25 |
| all | local vs full | 12 | 0 | 0 | 8 | 0 | 9 | 7 | 0 | 8 | 0.0078125 |
| all | selected vs full | 12 | 0 | 0 | 1 | 1 | 3 | 2 | 0 | 1 | 1 |
| all | selected vs local | 8 | 4 | 7 | 0 | 1 | 8 | 7 | 7 | 0 | 0.015625 |

Use the first answers only. Generated is the number of actual requests, not the sum over three policy views. The four local tasks share selected and local requests, so those comparisons have no independent contrast. Each start contributes 32 pristine project observations. Bookends, historical regression and retries are excluded. Out counts generated tokens. A solve requires public and independent checks. On independent checks alone the local, selected and full routes passed respectively 4/4/4 local, 0/4/4 direct and 2/3/4 transitive per start (each count is out of four). Relative to the distinct local attempts, selection gained six independent passes and lost one each time. That differs from counting verified rescues.

A rescue is two passes against two failures; a regression is the reverse. A new silent miss passes public checks but fails independently on both starts, with neither reference silent. Stable difference means both answers repeat within route but differ across routes. Gained and lost use **both-start verified** status, one vote per task. The two-sided exact sign calculation uses only discordant tasks and is undefined for none. These are descriptive contrasts on constructed, related fixtures, not a population test. In particular p=1 for one discordance does not establish equivalence.

## Output work

| References | Shorter than full | Shorter inputs | Fewer out S1 | Fewer out S2 | Fewer in both | Fraction both |
| --- | --- | --- | --- | --- | --- | --- |
| direct | selected | 4 | 1 | 1 | 1 | 25.0% |
| direct | local | 4 | 1 | 1 | 1 | 25.0% |
| local | selected | 4 | 0 | 0 | 0 | 0.0% |
| local | local | 4 | 0 | 0 | 0 | 0.0% |
| transitive | selected | 4 | 1 | 1 | 1 | 25.0% |
| transitive | local | 4 | 1 | 1 | 1 | 25.0% |
| all | selected | 12 | 2 | 2 | 2 | 16.7% |
| all | local | 12 | 2 | 2 | 2 | 16.7% |

Despite lowering input on all 12 tasks, selection produced 21 and 16 more output tokens in aggregate. The [frozen dependency oracle](public-164.md) found no omitted file, yet a transitive case still passed publicly and failed independently. The selector fails the no-regression screen. A full-context first attempt for transitive cases is a hypothesis for new data, not a policy qualified by choosing the losing stratum after seeing its outcome. No additional inference, memory intervention or timing claim.

## Reproduction

Run [`deep256_dependency_value.study`](../../../research/qwen4/deep256_dependency_value.py) on the original private directory for [public 167](public-167.md). Reopen the pinned receipts, not an inferred schedule or new run. The focused local checks passed (17 tests); portable CI also passed on the measured revision.

- Public 167 plan SHA-256: `fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3`
- Public 167 journal SHA-256: `10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6`
- Public 167 evidence SHA-256: `4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6`
- Aggregate SHA-256: `8ad5c2bc1d779129399b15ece9361d958b0d1cee8a7fbecb4aededf0b9d78455`
