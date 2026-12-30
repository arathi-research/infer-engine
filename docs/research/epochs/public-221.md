# Public 221 · Native production checkpoint on twelve distinct repairs

[Issue #221](https://github.com/arathi-research/infer-engine/issues/221) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/7a5feb97069b7f020293f2025c1c68f900e78ff9) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52828049355) · [Measurement lock](https://github.com/arathi-research/infer-engine/issues/221#issuecomment-8232876263) · [Reservation](https://github.com/arathi-research/infer-engine/issues/221#issuecomment-8232901013) · [Release](https://github.com/arathi-research/infer-engine/issues/221#issuecomment-8232973834)

**Stop the slot search. Do not promote 8,192 slots.** The 4,096-slot control reproduced the archived answers on all twelve project repairs and the arithmetic reset. The 8,192-slot worker changed three repairs. Keep 4,096 as the native reference and the original Strata Qwen4 256K service in production. No preset, boot selection or installed executable changed.

## What failed

The controller compared each complete worker output before allowing another worker to start. A1 matched [#213](public-213.md). B1 completed its batch, then failed at request 2, generated token index 60 (both zero-based). The bracket ended there: **two of four** processes ran. Neither B2 nor A2 started. This is a valid negative result for exact reproduction, not a speed or coding-quality comparison. No submission was executed or graded in this epoch.

| Request | Public repair | Shared input tokens restored | Identical initial output tokens | A1 output length | B1 output length |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | `library/lib_checkout_new` | 744 | 60 | 92 | 94 |
| 8 | `telemetry/incident_windows` | 512 | 29 | 142 | 132 |
| 10 | `telemetry/rollup_failures` | 512 | 55 | 80 | 71 |

The other nine repairs and the reset matched. Both processes stopped naturally on all 13 responses, with the same terminal IDs and no pending tokens. The three changed commit positions differed by exactly the change in output length. A1 emitted 944 visible tokens and B1 emitted 927. Comparing elapsed times would credit different work. **There is no new verified-repairs/hour, latency or speedup result.** The 44.56% saving from [#219](public-219.md) applies only to its smaller repeated panel. None of the three changed tasks were in that panel.

Post-run syntax inspection of the three changed Python code blocks found different syntax trees even after ignoring formatting and normalizing local variable names. One changed a loop guard, another used a slice, and the third omitted an import. This is not a semantic comparison. The first two repairs had passed both checks in #213; the third had failed both. The new answers could be equivalent, better or worse. They remain ungraded.

## Matched inputs and placement

One RTX 3090, i7-14700 and 64 GiB host. Both processes ran the exact #219 native executable and 28 external pins with Qwen4 35B-A3B IQ4_XS, 40 layers, 13 CPU workers, one 262,144-token K8V4 session, full greedy head, verifier windows up to eight, 512 MiB RAM checkpoint budget, no batching, draft or listener. Only the ranked expert count changed. These slots are cached layer/expert pairs, not simultaneous clients.

Both modes replayed the saved-prefix **B** input from #213 byte-for-byte, not its cold A control. Six library repairs, an arithmetic reset and six telemetry repairs used 10,588 prompt tokens per process, with a 6,168-token total output ceiling. The largest prompt was 1,067 tokens. Two saves and ten restores skipped 6,280 tokens. The same 144,194,384 bytes were captured and 1,441,943,840 bytes transferred for restores including verification readbacks in each process. The peak retained charge was 73,212,526 bytes. All three disagreements were on restored siblings; seven other siblings matched. This does not isolate a checkpoint fault.

| Work and capacity | A1 · 4,096 | B1 · 8,192 |
| --- | ---: | ---: |
| GPU expert allocation (MiB) | 6,656 | 13,312 |
| Planned free VRAM (MiB) | 11,496 | 4,840 |
| Minimum observed free VRAM (MiB) | 11,892 | 5,236 |
| CPU expert rows, repairs only | 824,839 | 281,074 |
| GPU expert rows, repairs only | 535,801 | 1,079,566 |
| GPU share of repair prompt routes | 39.38% | 79.34% |

Each process evaluated 4,252 repair tokens plus 56 reset tokens. The repair-only route totals reconcile to 4,252 × 40 × 8 = 1,360,640. These counters establish where the work ran, not the numerical cause of the changed predictions. There is only one sample per placement, no per-step logits, no matched cold counterpart at 8,192 and no within-placement repeat.

## Decision rules and recovery

The [registered gates](https://github.com/arathi-research/infer-engine/issues/221) require exact outputs before comparing the individual primary and holdout verdicts to #213. Only then may all 13 response costs and twelve checks be charged. The slower B must beat the faster A by at least 10% on total cost, 5% on first prediction and 5% in each project. Both primary improvements must exceed control drift, with control spreads at most 10%. No repair may regress by more than 3% on first prediction or checked cost. CPU prompt rows and dispatch time must both fall. A failed identity gate skips scoring rather than relaxing these limits.

Both workers drained. Each supplied a placement plan, two allocation checks and 13 request fences. The minimum system RAM available across 76 worker observations was 56.313 GiB. Both planned VRAM reserves cleared 2,048 MiB, and the measured minimum cleared the 1,536 MiB hard floor. All 124 observer samples were clean. Full-window swap reads, writes, direct scans, background scans and OOM kills had zero delta. There was one admission and no retry. The journal closed rejected and restored after 126.336 s; the authenticated original public answer returned by 128.947 s, inside the 1,320 s cap including 180 s reserved for recovery. The worker, router, both collectors, idle lane, sealed files and 256K alias were verified separately.

Before admission, 325 targeted portable tests and 148 overlapping host tests passed. Five earlier panels replayed, including the pressure rejection. Both real batches matched the linked tokenizer and stopped without the first GPU grant in the offline preflight. The independent grader controls covered 49 primary and 36 holdout cases, not the measured answers. After return, [offline replay](../../../research/qwen4/README.md#native-repair-qualification--public-221) reproduced the sealed rejection. Independent reconstruction checked all 26 responses, token and cursor identities, route counts, placement budgets and the absence of grading artifacts.

## Production breakpoint

1. **Native answer gate: failed.** Freeze this artifact and these three counterexamples. Do not try another slot count. The smallest isolation test is `incident_windows`: use its 700-token prompt and 29 shared generated tokens. Compare repeated cold and restored runs on both maps at identical token history. Capture the top two scores, margin and first differing layer or expert output before the changed pick. Separate run-to-run variation, restore effects and placement before changing arithmetic. Do not infer the cause from a token mismatch alone.
2. **Long-context gate: untested.** After reproducibility, exercise retrieval, continuation and private-branch isolation at 32K, 128K and near 256K. Size a bounded window for actual prefill; allocation is not evidence that these lengths work.
3. **Serving and rollback gate: untested.** This is a [standalone CLI](../../../README.md), not a drop-in replacement for the [live API](../../ops/serving.md). Require equivalent streaming, tool calls, cancellation, sustained memory safety and matched client-visible performance against stock. A separate reversible canary must demonstrate authenticated rollback before changing the default.

## Evidence identities

| Private evidence | SHA-256 |
| --- | --- |
| Native worker | `06ba258e6ad2bb606f4bf226762332e6bd3cf5054a1020500184801a9f1b9f0e` |
| #219 parent plan | `a50704c992eca233d7f672945c19c5b81d616f4fa07ae7a9a017389abfc98241` |
| #213 expected output and cursor identity | `60b52da4ea5ea64d6c52e7adf1d2b3f5ebaf34c37fef8b3f0be698a0e33bc30a` |
| Matched requests and token specs | `7fbc6466fefe7de94566a03f80e0fa61023a24fa370a6f35e7214542ee9ce0ca` |
| Frozen plan | `db726bfc2e50150b56d3d46e8a8aa538e23dbd27e54de145654bad2b76b4c373` |
| Panel file | `b374e519182120196049a7a6a54aa3d45af05822922d829e88c6885e50fc8ff4` |
| Worker metrics | `e60c2e5bda0a42315df50ec3bc6cddaccea00b19d3a62fedcb156a4e17ec4e47` |
| Return proof | `7c2c8769f43e2711c6ed9f88afb20e37896b008d372eed9abac5430496b24e29` |
| Verified return file | `af2c65c6013503e40ee874e8ed0051ebfd3008d5ed4bae0f035793fbc6d5cb3a` |
| Sealed decision | `62888e1126ac5aafc792d6eb5b664b36a27544bb4335a69b15c83da9c522b45a` |
