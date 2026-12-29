# Public 173 · Choose a better first call, not a blanket retry

[Issue #173](https://github.com/arathi-research/infer-engine/issues/173) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/c0201372d8c577e4c95cbb150a7864116696a378) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52587126808)

**Retain.** Full first solved 12/12 twice. Starting local and retrying with full context recovered 12/12 but used 20 calls instead of 12 and produced 1,484 output tokens instead of 933. Neither selected retry policy saw the silent failure.

## Final decision: keep full first as the reference

None of the alternatives retained every solve, cut actual input by at least 25% **in each project**, and cost no more at every nonnegative output price against both full starts. No new default, kernel, memory policy or inference service was deployed. This closes experiment 15 of 15.

## Observed paths

- `eager`: full project context first; on a public failure allow one revision of that answer.
- `selected_feedback`: use only selected source, then revise that same answer on public failure.
- `selected_full` and `local_full`: after a public failure charge the first attempt plus the observed pristine full call for the same task and start. No invented answer or feedback transfer.

| Project | Start | Path | Calls | Extra | In | Out | Public failures | Independent failures | Final silent | Solved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| library | S1 | eager | 6 | 0 | 6301 | 560 | 0 | 0 | 0 | 6 |
| library | S1 | selected_feedback | 6 | 0 | 2463 | 548 | 0 | 1 | 1 | 5 |
| library | S1 | selected_full | 6 | 0 | 2463 | 548 | 0 | 1 | 1 | 5 |
| library | S1 | local_full | 10 | 4 | 6102 | 898 | 4 | 2 | 0 | 6 |
| library | S2 | eager | 6 | 0 | 6301 | 560 | 0 | 0 | 0 | 6 |
| library | S2 | selected_feedback | 6 | 0 | 2463 | 548 | 0 | 1 | 1 | 5 |
| library | S2 | selected_full | 6 | 0 | 2463 | 548 | 0 | 1 | 1 | 5 |
| library | S2 | local_full | 10 | 4 | 6102 | 903 | 4 | 2 | 0 | 6 |
| telemetry | S1 | eager | 6 | 0 | 4231 | 373 | 0 | 0 | 0 | 6 |
| telemetry | S1 | selected_feedback | 6 | 0 | 1600 | 406 | 0 | 0 | 0 | 6 |
| telemetry | S1 | selected_full | 6 | 0 | 1600 | 406 | 0 | 0 | 0 | 6 |
| telemetry | S1 | local_full | 10 | 4 | 4030 | 586 | 4 | 4 | 0 | 6 |
| telemetry | S2 | eager | 6 | 0 | 4231 | 373 | 0 | 0 | 0 | 6 |
| telemetry | S2 | selected_feedback | 6 | 0 | 1600 | 401 | 0 | 0 | 0 | 6 |
| telemetry | S2 | selected_full | 6 | 0 | 1600 | 401 | 0 | 0 | 0 | 6 |
| telemetry | S2 | local_full | 10 | 4 | 4030 | 581 | 4 | 4 | 0 | 6 |

Failures count all charged attempts, including those recovered. Final silent means public pass and independent failure on the returned answer. At most one extra call per task. The separate historical sentinel retained the full policy, passing on its second call in each start: one initial public and independent failure, 11,217 input and 386 output tokens per start. It never subsidizes the project comparison.

## Total and worst-case task cost

Each cell is **six-task total / largest single-task bill** for `input + p × output`, including all retries. These prices are sensitivity points, not measured durations or hardware ratios.

| Project | Start | Path | p=1 | p=4 | p=16 | p=64 |
| --- | --- | --- | --- | --- | --- | --- |
| library | S1 | eager | 6861 / 1174 | 8541 / 1495 | 15261 / 2791 | 42141 / 8023 |
| library | S1 | selected_feedback | 3011 / 602 | 4655 / 881 | 11231 / 2060 | 37535 / 7292 |
| library | S1 | selected_full | 3011 / 602 | 4655 / 881 | 11231 / 2060 | 37535 / 7292 |
| library | S1 | local_full | 7000 / 1609 | 9694 / 2227 | 20470 / 4699 | 63574 / 14587 |
| library | S2 | eager | 6861 / 1174 | 8541 / 1495 | 15261 / 2791 | 42141 / 8023 |
| library | S2 | selected_feedback | 3011 / 602 | 4655 / 881 | 11231 / 2060 | 37535 / 7292 |
| library | S2 | selected_full | 3011 / 602 | 4655 / 881 | 11231 / 2060 | 37535 / 7292 |
| library | S2 | local_full | 7005 / 1609 | 9714 / 2227 | 20550 / 4699 | 63894 / 14587 |
| telemetry | S1 | eager | 4604 / 833 | 5723 / 1232 | 10199 / 2828 | 28103 / 9212 |
| telemetry | S1 | selected_feedback | 2006 / 366 | 3224 / 864 | 8096 / 2856 | 27584 / 10824 |
| telemetry | S1 | selected_full | 2006 / 366 | 3224 / 864 | 8096 / 2856 | 27584 / 10824 |
| telemetry | S1 | local_full | 4616 / 1104 | 6374 / 1554 | 13406 / 3354 | 41534 / 10824 |
| telemetry | S2 | eager | 4604 / 833 | 5723 / 1232 | 10199 / 2828 | 28103 / 9212 |
| telemetry | S2 | selected_feedback | 2001 / 366 | 3204 / 844 | 8016 / 2776 | 27264 / 10504 |
| telemetry | S2 | selected_full | 2001 / 366 | 3204 / 844 | 8016 / 2776 | 27264 / 10504 |
| telemetry | S2 | local_full | 4611 / 1104 | 6354 / 1554 | 13326 / 3354 | 41214 / 10554 |

## Exact crossover versus eager

| Project | Start | Path | Δ in | Δ out | Tie at p ≥ 0 | Preserves solves | Saves ≥25% input | Never costs more |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| library | S1 | selected_feedback | -3838 | -12 | none | False | True | True |
| library | S1 | selected_full | -3838 | -12 | none | False | True | True |
| library | S1 | local_full | -199 | 338 | 199/338 | True | False | False |
| library | S2 | selected_feedback | -3838 | -12 | none | False | True | True |
| library | S2 | selected_full | -3838 | -12 | none | False | True | True |
| library | S2 | local_full | -199 | 343 | 199/343 | True | False | False |
| telemetry | S1 | selected_feedback | -2631 | 33 | 877/11 | True | True | False |
| telemetry | S1 | selected_full | -2631 | 33 | 877/11 | True | True | False |
| telemetry | S1 | local_full | -201 | 213 | 67/71 | True | False | False |
| telemetry | S2 | selected_feedback | -2631 | 28 | 2631/28 | True | True | False |
| telemetry | S2 | selected_full | -2631 | 28 | 2631/28 | True | True | False |
| telemetry | S2 | local_full | -201 | 208 | 201/208 | True | False | False |

Both full starts have identical aggregate inputs, outputs and solve sets by project, so each row represents comparisons to **both**. A tie is the exact nonnegative root of `Δin + p × Δout = 0`. Never more expensive across that range requires both coefficients nonpositive. Telemetry selection wins in total at all four sampled prices but can cost more above the two listed crossover prices; its worst task already costs more at 64. On library, selection is strictly cheaper yet misses the same transitive repair. Public acceptance prevents both selected fallbacks.

For both starts, local-first saved just 400 of 10,532 input tokens (3.8%) across projects, generated 551 additional tokens and needed eight additional calls. It costs more at every tested price. No timing is inferred from this replay. For a future independent evaluation, test a stronger first-call representation of multi-file policy rules and independently verifiable checks; do not route by task labels learned after grading. On hardware, replay matched token streams before claiming a speedup from [the larger arena](public-168.md). Both research windows ended with the stock service restored; no new window here.

## Reproduction

Run [`deep256_repair_frontier.study`](../../../research/qwen4/deep256_repair_frontier.py) on the original private directory for [public 167](public-167.md). Reopen the pinned receipts, not an inferred schedule or new run. The focused local checks passed (17 tests); portable CI also passed on the measured revision.

- Public 167 plan SHA-256: `fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3`
- Public 167 journal SHA-256: `10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6`
- Public 167 evidence SHA-256: `4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6`
- Public 170 aggregate SHA-256: `8ad5c2bc1d779129399b15ece9361d958b0d1cee8a7fbecb4aededf0b9d78455`
- Aggregate SHA-256: `67cac79a6191f1970837157759730e9042a0d20cf6b801b145268be1fe0824d5`
