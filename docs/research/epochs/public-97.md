# Public 97 · Lazy repository loading

**Retain stock.** Sending the task alone first and loading the repository only on failure would save input tokens in every projection. But two of eight pairings lost the same repair. Both attempts failed the primary check on that task. Stock solved it by revising its first answer, an opportunity the proposed two-call route gives up. Do not advance this route to a live comparison.

[Registration](https://github.com/arathi-research/infer-engine/issues/97) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/772e3638eccce2cc069c6d653c7f274a07548c6b) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52424936926) · [PR #98](https://github.com/arathi-research/infer-engine/pull/98) · [Offline harness](../../../research/qwen4/README.md#lazy-repository-loading--public-97)

## What the controls observed

- **Full A1 and A2** are the unpinned stock controls from [historical 43](43.md). Each started with the repository and allowed a retry with feedback. Both solved the same 13/16 original repairs on the first attempt and 14/16 after retry. Both solved 4/6 transfer tasks on the first attempt and finished with the same four. Each control used 106,412 uncached input tokens on the original repository and 27,305 on transfer, including retries. The better verified rates were 1,130.0 and 986.2 repairs/hour respectively.
- **Direct A1 and A2** are the short stock controls from [public 89](public-89.md). Each task included its public contract and broken function, without the repository. A1 solved 12/16 original repairs (three stock solves lost, one gained); A2 solved 9/16 (five lost, none gained). Each solved 3/6 transfer tasks (one lost, none gained). Cold inputs totaled 6,204 and 3,125 tokens per arm respectively.

The 22 tasks matched in order, rendered first requests for each format, extracted subjects and graders, despite five differing enclosing source hashes. Both studies used stock Qwen4 35B-A3B IQ4_XS, K8V4, adaptive draft depth 4, minimum p 0.5, 13 pool workers, greedy decoding, seed 173 and a 768-token cap. These were short workloads, not 256K prompts.

## What the route projects

Only a failed primary check sends the task to a fresh full first writer, without the direct answer or feedback. Independent checks count for verification only. A rescue is a verified fallback. Losses and gains compare task identities against the union of both full controls’ final solves. Every pairing in each repository must lose **zero** solves, save **at least 25%** of uncached input tokens and beat the better full rate by **at least 10%**.

| Repository | Direct | Full | Fallbacks / rescues | Solved | Lost / gained | Input tokens (saved) | Wall s | Verified/h (gain) | Failed gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original | A1 | A1 | 4 / 3 | 15/16 | 0 / 1 | 28,355 (73.4%) | 24.020 | 2,248.1 (+99.0%) | None |
| Original | A1 | A2 | 4 / 3 | 15/16 | 0 / 1 | 28,355 (73.4%) | 24.104 | 2,240.3 (+98.3%) | None |
| Original | A2 | A1 | 7 / 4 | 13/16 | 1 / 0 | 44,918 (57.8%) | 31.492 | 1,486.1 (+31.5%) | Solve loss |
| Original | A2 | A2 | 7 / 4 | 13/16 | 1 / 0 | 44,918 (57.8%) | 31.694 | 1,476.6 (+30.7%) | Solve loss |
| Transfer | A1 | A1 | 3 / 1 | 4/6 | 0 / 0 | 13,082 (52.1%) | 11.379 | 1,265.5 (+28.3%) | None |
| Transfer | A1 | A2 | 3 / 1 | 4/6 | 0 / 0 | 13,082 (52.1%) | 11.361 | 1,267.5 (+28.5%) | None |
| Transfer | A2 | A1 | 3 / 1 | 4/6 | 0 / 0 | 13,082 (52.1%) | 11.655 | 1,235.5 (+25.3%) | None |
| Transfer | A2 | A2 | 3 / 1 | 4/6 | 0 / 0 | 13,082 (52.1%) | 11.637 | 1,237.5 (+25.5%) | None |

Every routed prompt is charged cold. Each repository pays for all direct calls through verdict plus the entire unassigned short-panel time excluding the tool. Fallbacks add the historical full rows minus unused retry calls and retry checks, plus residual full-panel time once. These crossings reuse observations, not independent samples. Their range is not a confidence interval. A routed run could change cache state, expert placement, answers and timing. **No routed speedup was measured.**

## Can the lost repair be recovered?

The failed direct answer did trigger fallback. Neither full first writer solved it; both ordinary full retries did. No hidden check prevented escalation. Choosing the better direct arm after seeing the results would hide this failure.

Nor was there a free shared checkpoint. The common public prefixes were 5,151 tokens on the original repository and 2,813 on transfer. Historical pins covered 5,020 and 2,677 tokens respectively. On the full writer renders (88,732 and 20,045 total input tokens before retries), no existing shareable stock cut covered the public prefix without an extra prefill split. This is a structural finding, not an observed cache hit or evidence of equivalent restored state.

**Next hypothesis:** keep two calls, but ask the repository-aware writer to revise the task’s own untrusted failed answer using only its public check reason. No hidden grades, third call or cross-task state. If that restores the lost solve with other costs unchanged, the tighter failing original pairing allows **8.854 s and 34,891 extra input tokens** across seven fallbacks. Transfer allows only **1.619 s and 7,396 tokens** across three. These are whole-repository limits, not per-request allowances. Test on independent data, not the known failure. Stop if either repository loses any stock solve, saves less than 25% of input tokens or improves verified throughput by less than 10%.

Offline only. No inference requests, GPU reservation, service interruption or deployment. Receipt SHA-256: `bc96e41a655aaa4650b0d54a5bbdc784dd2cd42dcb080500cd8178d31172727e`.
