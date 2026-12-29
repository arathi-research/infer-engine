# Public 112 · Can we isolate paging during a private measurement?

[Issue #112](https://github.com/arathi-research/infer-engine/issues/112) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/e8965676fe7b68c88511381fc080274aa1324d38) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52435050026)

**Retain.** All 60 intervals reconciled with stable worker identity and no host swap activity. This is a usable quiet baseline, not a demonstration of positive attribution on this host. Keep the existing timing veto.

## Prospective observation

Take 61 passive private observations one second apart without model calls, pressure injection, swap configuration changes, privileged sampling or service changes. Fence each cgroup scan with boot and system `pswpin` / `pswpout` counters. Use the monotonic boot clock. Bind the worker to its hierarchy, device and inode, process membership and process start ticks rather than a PID or unit name alone.

| Check | Observed |
| --- | --- |
| System intervals covered | 60 / 60 |
| Stable worker | yes |
| System pages read / written | 0 / 0 |
| Reconciled cgroup intervals | 60 / 60 |
| Unknown intervals | 0 |
| Intervals with positive attribution | 0 |
| Contributor-interval pairs | 0 |

Read `memory.stat` on the path from the root to the stock worker, including every sibling at each level. Reconcile read and write counts separately at **every** parent-child boundary and check the root against host deltas. Count contributors only on the disjoint frontier, not again at their ancestors. Do not repair a mismatch by attributing the residual to the model. A gap, reset, member turnover, tree churn, missing field, overlapping identity or movement within an observation can leave attribution unknown. In-scan movement still counts toward the global veto, including the final scan.

## Decision

The passive comparison is complete. There were no counts to allocate, so the positive-attribution screen cannot pass. Controlled tests cover nested double-counting, balanced but inconsistent directions, competing contributors, moving final samples, resets and changing process generations. Synthetic changes do not establish attribution of a real event.

In particular, this does not explain or reverse the [public 95](public-95.md) rejection. Require another independent, quiet preflight for an actual reservation and keep the live observer through stock restoration. A quiet minute is not a timing qualification. Page movement during the measurement invalidates the comparison regardless of attribution.

## Reproduction

Use [`deep256_paging_fences.capture(destination)`](../../../research/qwen4/deep256_paging_fences.py) with a fresh private destination, then `study(destination)`. Replay reads the sealed file only. The aggregate uses sorted two-space JSON with a final newline. The focused local checks passed (9 tests); portable CI also passed on the measured revision.

- Passive snapshot SHA-256: `a6fed78b52d6d5db38406440bb1dca3920f6d8b13174271ea3fdeac70b740700`
- Aggregate SHA-256: `669bafa2ea1536fe317a4017b93ffeca4d44b6fd0b1182a5bb93c19c45c92920`
