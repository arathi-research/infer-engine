# Public 143 · When fallback alone exhausts the retry budget

[Issue #143](https://github.com/arathi-research/infer-engine/issues/143) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/ab988b515b0965672fd01bc17f7abccea6b12849) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52561044026)

**Retain.** The bounded policy preserved the new-task eager solves and covered the historical regression separately. It passed 12/12 dispatch orders but 0/12 settlement orders: mandatory calls alone exceeded the input budget.

## Fixed-response sensitivity, not new generations

Use the authenticated [two harder starts](public-137.md). For each six-task domain verify pristine short and full input costs by task across starts. Keep both actual orders and their five other cyclic shifts. These 24 replays reuse the same 12 tasks: do not count them as independent samples. Reordering here tests a budget decision, not a model's response to a different workload.

Each task first calls short. On a public failure it **must** call a fresh full request. Only after a second public failure may it buy one feedback call. Admit that optional call if the charged prefix plus every untouched short request plus the current task's pristine full cost + 1,536 tokens stays within 75% of the domain's eager **first-only** input bill. Use integer arithmetic at equality. Do not look ahead at feedback cost, results, hidden grades or future fallbacks. Charge observed inputs, including the actual failed answer, after admission. Check the ceiling separately on all observed optional answers, even the ones denied. The rule protects future short calls, not future required full calls.

## Reference routes

The first-only comparator is intentionally stricter than the **actual** eager path, which pays for its own revisions. Eager, fresh and insured below use the original public routing decisions. Negative savings mean an overrun. Exclude warm-up, tools and the separate historical regression.

| Group | Start | Route | Solved | Calls | Inputs | Outputs | Saved vs first-only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | eager | 6 | 6 | 12,452 | 997 | 0.0% |
| dispatch | S1 | fresh | 6 | 6 | 2,042 | 993 | 83.6% |
| dispatch | S1 | insured | 6 | 6 | 2,042 | 993 | 83.6% |
| dispatch | S2 | eager | 6 | 6 | 12,452 | 992 | 0.0% |
| dispatch | S2 | fresh | 6 | 6 | 2,042 | 993 | 83.6% |
| dispatch | S2 | insured | 6 | 6 | 2,042 | 993 | 83.6% |
| settlement | S1 | eager | 3 | 9 | 34,638 | 2,723 | -55.1% |
| settlement | S1 | fresh | 3 | 11 | 22,026 | 3,241 | 1.4% |
| settlement | S1 | insured | 3 | 14 | 34,380 | 4,231 | -54.0% |
| settlement | S2 | eager | 2 | 10 | 38,593 | 2,986 | -72.8% |
| settlement | S2 | fresh | 3 | 12 | 25,768 | 3,552 | -15.4% |
| settlement | S2 | insured | 3 | 15 | 38,088 | 4,494 | -70.6% |

## Can skipping optional feedback even meet the target?

| Group | Start | Eager first-only | 75% limit | Mandatory | Over limit | Bound breaches | Distinct denied | Passing shifts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | 12,452 | 9,339 | 2,042 | -7,297 | 0 | 0 | 6 |
| dispatch | S2 | 12,452 | 9,339 | 2,042 | -7,297 | 0 | 0 | 6 |
| settlement | S1 | 22,328 | 16,746 | 22,026 | +5,280 | 0 | 3 | 0 |
| settlement | S2 | 22,328 | 16,746 | 25,768 | +9,022 | 0 | 3 | 0 |

Mandatory = the short bill plus every required fresh full call. Over limit is signed. It is an order-independent lower bound on this policy family **for the recorded outcomes**. Distinct denied counts tasks with feedback suppressed in at least one rotation, not decisions summed across rotations. Passing requires the saving, no ceiling breach and no verified task lost against either actual eager start. The domain also requires that no observed denied retry would have breached the ceiling.

Dispatch saved 83.6% and needed no fallbacks. In settlement, **skipping every optional retry** still exceeded the 16,746-token ceiling by 5,280 or 9,022 tokens. The eligibility test is already infeasible on these two mandatory paths. This does not contradict the [fixed payload screen](public-135.md): its guarantee stopped at three extra calls and these starts required five or six full fallbacks before feedback.

## Order sensitivity

| Domain | Start | Shift | Bills | Calls | Admit | Deny | Input tokens | Outputs | Saved | Verified | Lost vs S1/S2 | Lost vs insured | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | 0, 1, 2, 3, 4, 5 | 6 | 6 | 0 | 0 | 2,042 | 993 | 83.6% | 6 | 0/0 | 0 | True |
| dispatch | S2 | 0, 1, 2, 3, 4, 5 | 6 | 6 | 0 | 0 | 2,042 | 993 | 83.6% | 6 | 0/0 | 0 | True |
| settlement | S1 | 0, 1 | 2 | 12 | 1 | 2 | 26,018 | 3,516 | -16.5% | 3 | 0/0 | 0 | False |
| settlement | S1 | 2 | 1 | 12 | 1 | 2 | 26,472 | 3,712 | -18.6% | 3 | 0/0 | 0 | False |
| settlement | S1 | 3, 4, 5 | 3 | 12 | 1 | 2 | 25,942 | 3,485 | -16.2% | 3 | 0/0 | 0 | False |
| settlement | S2 | 0, 5 | 2 | 13 | 1 | 2 | 29,694 | 3,792 | -33.0% | 3 | 0/0 | 0 | False |
| settlement | S2 | 1 | 1 | 12 | 0 | 3 | 25,768 | 3,552 | -15.4% | 3 | 0/0 | 0 | False |
| settlement | S2 | 2, 3 | 2 | 13 | 1 | 2 | 30,170 | 3,979 | -35.1% | 3 | 0/0 | 0 | False |
| settlement | S2 | 4 | 1 | 13 | 1 | 2 | 29,760 | 3,827 | -33.3% | 3 | 0/0 | 0 | False |

Group identical counts for legibility; each shift in a row is an individual observed-order replay. Shift zero is the measured order. Bills denotes the number of represented shifts. Admit and deny refer only to optional feedback requests. Lost counts are paired by task, not net changes in solve totals.

All 12 dispatch rotations passed, and none of the 12 settlement rotations did. The budget dropped optional feedback on three distinct tasks across shifts. It admitted one retry in 11 settlement rotations and none in one. No observed retry exceeded its bound. There were no lost solves against either eager start or unrestricted insurance on the new tasks, but no additional solve over the fresh-only route. Changing order shifted spending, not the verdict.

## Historical regression and decision

Charge the [previously lost repair](public-131.md) outside the six-task budget, keeping its ordinary insurance. On S1 it passed short (one call, 336 inputs, 192 outputs). On S2 the two-call route failed (5,830 inputs, 370 outputs); the feedback call recovered it (three calls total, 11,553 inputs, 568 outputs). Eager solved both in two calls at 11,217 inputs each. This is a separate sentinel, not a way to include its solve in the new-task totals.

**Do not install a global short-first policy or this budget.** The relevant decision comes earlier: which inputs merit full context before the first attempt? Test a selector on unseen workloads with a frozen rule that can use only pre-request information; do not hard-code these groups or route from hidden verdicts. This is the end of the registered 15 comparisons. The host return in public 137 excluded timing. No reordering, routing, retries, model defaults or services were changed in production.

## Reproduction

Run [`deep256_budget_frontier.study`](../../../research/qwen4/deep256_budget_frontier.py) on the original private public 137 directory. The [input reader](../../../research/qwen4/deep256_dual_inputs.py) checks the source plan, journal and evidence against their frozen pins. This is an offline comparison, not another reservation. No timing is authorized. The focused local checks passed (19 tests); portable CI also passed on the measured revision.

- Source plan SHA-256: `88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c`
- Source journal SHA-256: `a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a`
- Source evidence SHA-256: `76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93`
- Input census SHA-256: `ea783c29e59f3f88cf0122373096105df1bf1afe0170b77632f75091e5ebbcb3`
- Aggregate SHA-256: `3266f3766096cd9d3a8abdad8902018f75faed7f2b46b5635039b92d92db1860`
