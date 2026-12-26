# Public epoch 31 · Fixed speculative window costs

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/31) · [Earlier draft comparison](public-29.md) · [Harness](../../../research/qwen4/deep256_campaign_policy.py)

## Result · blocked, keep adaptive costs

Both controls solved the same 14 jobs. Fixed costs lost `launcher-options` twice, then `blocked-contrast` and `picker-availability` on B2. Neither candidate gained a solve. **Do not combine this policy with [expert placement](https://github.com/arathi-research/infer-engine/issues/32).** Even without timing, the no-loss and repeatability conditions failed.

All six workers finished. The full-window observer recorded **one 4 KiB host swap-in**, no swap-out and no safety violation across 291 samples (longest gap 1.002 s). Worker cgroups had zero swap and no OOM; neither worker-local nor release samples identified the source. The registered rule invalidates the entire timing bracket. No rate, confidence interval or speed verdict. Latency and CPU below are quarantined diagnostics, not comparative evidence. No retry.

| Start | Verified / 22 | Original + transfer | Independent / 4 | Generated | Drafts accepted / offered | Lookup offers | Verdict p95, s | Mean process cores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 adaptive | 14 | 11 + 3 | 2 | 5,750 | 4,631 / 4,917 | 4,209 | 1.442 | 8.02 |
| B1 fixed | 13 | 10 + 3 | 2 | 5,747 | 4,910 / 5,259 | 4,053 | 1.414 | 7.69 |
| B2 fixed | 11 | 8 + 3 | 1 | 5,801 | 4,938 / 5,314 | 4,070 | 1.431 | 7.43 |
| A2 adaptive | 14 | 11 + 3 | 2 | 5,730 | 4,590 / 4,860 | 3,916 | 1.403 | 7.67 |

Each panel included 9,329 writer input tokens, no reused prefix, both draft sources and the required tool. The independent checks are a subset, not extra solves. All four missed `assign_booths`, `batch-completeness`, `deferred-wall`, `dock_windows`, `first-writer-latency`, `shipment_route`, `subtree-deltas` and `utf8-clipping`.

Seven answer hashes changed within **each** recipe. Both changed `batch-completeness`, `bracket-metric`, `first-writer-latency`, `picker-availability` and `quote_packs`. Only stock also changed `slot-coverage` and `utf8-clipping`; only fixed costs also changed `blocked-contrast` and `recursive-schema`. Eleven answers were identical across all four starts. Different answers do not always imply different grades. The controls were not deterministic, so the counts do not establish which numerical change caused any particular failure.

### Did the policy do different work?

Yes. On every traced writer, the first difference was the third observed round, before any acceptance-count divergence. Stock chose two width-12 and four width-6 lookups; fixed costs chose six width-4 MTP windows. Only two traced answers matched across recipes. Over all six writers A0 executed 124 lookup, 69 MTP and five single-token rounds; B0 executed 37, 151 and five. This is executed work after graph fitting, not a reconstruction of what an untraced controller proposed. Each trace reconciled through the tool header and was deleted.

All starts retained 9,400 of 10,240 expert slots and zero PCIe decode share. During prefill the 13-worker pool can take experts with at most eight tokens in chunks of at most 3,072 tokens. The four measured workers saw 8,240 / 7,889 / 7,953 / 8,355 writer misses respectively, all on the pool. Minimum available RAM 40.57 GiB, minimum free VRAM 1,957 MiB, peak worker cgroup 26.22 GiB (headroom rounded down, peak rounded up).

[Source](https://github.com/arathi-research/infer-engine/commit/94ecc03353b3fd1d47e2627c0f5304cc21f6bc0e) · [Reservation](https://github.com/arathi-research/infer-engine/issues/31#issuecomment-8105242971) · [Verified release](https://github.com/arathi-research/infer-engine/issues/31#issuecomment-8105386905). Charged 290.411 s; cumulative 1,163.768 s. Original 256K service and router verified after ten clean release samples per drain. No deployment.

- Frozen plan: `9f12dd9871d81f6fe0d63356e930deb4f9b8a9664565d40cf7ee48181664336a`
- Rejected-window evidence: `872941ee5638b5def7acdb777c536d73499c93785cff99df3fe359c626db163a`
- Carry-forward journal: `77b2bd7199bfbb047086a9472d08ac1adbe3884328598b452eb5594e8d4c69bb`

## Design

Can fixed window costs improve verified repairs per hour without sacrificing any stock solve? Only B sets `STRATA_SPEC_FIXED=1`. This uses the built-in cost curve instead of learning window prices from round times. It does **not** freeze acceptance history, disable suffix lookup, disable prompt CPU sharing or force GPU placement. The bundled deterministic switch would change several of those at once.

One RTX 3090, Qwen4 35B-A3B IQ4_XS, Dec 7 MTP4, minimum p 0.5, K8V4, one 262,144-token slot and 13 pool workers. Four uninstrumented fresh starts A1 / B1 / B2 / A2. Each runs the warm-up, the same 16 original and six transfer jobs with four additional independent checks, and an exact tool. Greedy seed 173, 768 tokens per writer, no thinking, retry or prefix reuse. Include failures, grading and the tool in wall time. Compare both B starts to both controls. Each 95% interval resamples 22 matched tasks 10,000 times, charging fixed panel costs once and reselecting the faster control. The intervals describe these tasks, not variation across machines or long sessions.

After timing, separate A0 and B0 processes trace the first six writers. A tool header delimits the sample; an ungraded writer flushes the buffer. Compare executed widths and sources, not just draft acceptance. The trace writes themselves may influence adaptive costs. Do not equate instrumented schedules with measured ones. Raw token columns are discarded on success or failure.

## Admission and decision

On `epoch/31-draft-costs-live`, use `run_deep256_campaign.py` with `--issue 31 --track draft-costs`. The original reviewed ledger digest, remainder digest and last single-window journal digest bind `--after-paging`, `--stability-parent` and `--policy-parent` respectively. Freeze before `--execute`. Budget: 900 s including at least 180 s for recovery. Minimum pre-admission work allowance 670 s. Preserve earlier charges, identity, release evidence and expiry. No fresh budget or retries.

Both candidates must preserve all reference solves, share at least six original solves and reproduce answers and verdicts within each recipe. A speed lead needs identical outputs, at least 5% more verified work beyond control drift and paired lower limits above parity. A separate quality lead needs two extra solves and at least 85% of the faster rate. No greater than 3% unchanged-work regression. Require evidence of an actual schedule change before considering a combination. Neither short-panel evidence nor this research PR qualifies a deployment.
