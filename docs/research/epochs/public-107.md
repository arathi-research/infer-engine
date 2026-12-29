# Public 107 · Which subagent should run first on one slot?

[Issue #107](https://github.com/arathi-research/infer-engine/issues/107) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/3b76edb89e86160ccef92763be344ec6ebd818a5) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52432753936)

**Retain.** Sorting by prompt size cut mean completion by 5.4–7.0% in replay, but nearly doubled time to the first verified transfer fix. Even perfect duration knowledge could not reach 10% mean savings on these waves.

## Fixed-service experiment

Use both authenticated stock starts from [public 89](public-89.md), not the experimental kernel arms. In each start form separate batches of 16 original and six transfer jobs. All are ready at time zero on one non-preemptive slot. Retain the actual cold service cost through grading for every job, including failures. Charge the nonnegative short-panel residual after subtracting tool time and service times once at the start of **each standalone wave**. These are not two sequential parts of a repriced run.

Freeze manifest order (FCFS) and stable ascending rendered prompt length before reading outcomes. Compare the mean of cumulative completion times; prompt regret is the difference to shortest **observed** service time first. That last order is an infeasible lower bound on mean completion: swapping adjacent jobs so the shorter one goes first advances one completion and leaves all later completions unchanged. It cannot optimize for which answers verify.

| Stock | Wave | Fixed overhead s | Verified | Mean FCFS s | Mean prompt s | Mean saved | Oracle mean s | Prompt regret s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | original | 0.005 | 12/16 | 7.012 | 6.592 | 6.0% | 6.529 | 0.063 |
| A1 | transfer | 0.005 | 3/6 | 3.606 | 3.410 | 5.4% | 3.398 | 0.012 |
| A2 | original | 0.005 | 9/16 | 7.121 | 6.733 | 5.4% | 6.681 | 0.052 |
| A2 | transfer | 0.005 | 3/6 | 3.780 | 3.515 | 7.0% | 3.506 | 0.009 |

## Time to first useful answer

| Stock | Wave | First FCFS s | First prompt s | First oracle s | All orders p95 = wall s | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | original | 1.189 | 0.981 | 0.465 | 14.900 | False |
| A1 | transfer | 1.949 | 3.816 | 3.816 | 6.112 | False |
| A2 | original | 1.220 | 0.990 | 0.478 | 15.412 | False |
| A2 | transfer | 1.994 | 3.903 | 3.903 | 6.388 | False |

Nearest-rank p95 lands on the final completion at both sample sizes, so it cannot discriminate these orders. The 3% p95 tolerance holds by construction; total time and the solved sets do not change. On the transfer tasks the first verified fix slipped by 1.867 and 1.909 seconds respectively, failing the no-delay requirement.

The oracle could at most save 6.9%, 5.8%, 6.2% and 7.2% in table order. Do not spend another iteration predicting single-job duration on this fixed-cost panel. To change throughput, reduce service cost, share work or change actual concurrency. This replay does not test dynamic arrivals, cancellation, priority classes, prefix locality, or quality changes under reordered execution.

## Reproduction

Use [`deep256_schedule_wave.study(source)`](../../../research/qwen4/deep256_schedule_wave.py) on the sealed public-89 directory. The private aggregate uses sorted two-space JSON with a final newline. The focused local checks passed (11 tests); portable CI also passed on the measured revision.

- Stock A1 SHA-256: `05032f585458684d53a9dccd47442ae6481c4a270f02fb410f45b1537bae5354`
- Stock A2 SHA-256: `0daedc5b3729f42fbe224c506b9b25f5e4354c4c455b08bfdd645d3dfd046711`
- Stock plan SHA-256: `9a541251aa9dfd366a98bb31933dcfc9934542d6e3ab2ac7bb8fd6fd06d4294d`
- Aggregate SHA-256: `0dff7f3dd45e75f5e55de5435ce9af07da83053f9b8299c854efe4e36f773e8b`
