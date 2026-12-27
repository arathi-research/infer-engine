# Public 50 · Chronological admission replay

**Retain stock.** The [single proposed gain change](https://github.com/arathi-research/infer-engine/issues/50) from 1.5 to 2.0 saved **0 bytes**. The smallest selected gain in all 1,261 recorded moves was already 2.0. All 24 requests have identical counter vectors under both rules. The 10% copy reduction requirement failed independently in both strata. No live comparison, additional reservation or deployment.

## Stock reconstruction

The [native replay](../../../research/qwen4/deep256_adaptive_replay.cpp) rebuilt direct and inverse slot ownership and the changing RAM map from [public 49](public-49.md), not from a fixed ranking or the earlier host-planned capture. It matched every prelaunch map, flag, ordered choice, float snapshot, retirement, publication age, request drain and writer count. The other map started from the same state and made its own decisions on the same ordered routes. The warm and first coding requests did not regress.

An independent profile pass observed 9,735 distinct layer–expert pairs, 1,174 of them both resident and absent. The native replay included 1,105 verifier launches, 1,095 decode steps and 273 selection points. The counters below cover the 22 coding requests only. All columns apply to **both** thresholds.

| Fixed-route counter | Writers 1–16 | Writers 17–22 |
|---|---:|---:|
| Total H2D + D2H (MiB) | 3,422.25 | 182.00 |
| H2D bytes | 1,985,085,440 | 144,834,560 |
| D2H bytes | 1,603,403,776 | 46,006,272 |
| Admitted / subsequently used | 1,165 / 1,137 | 85 / 67 |
| Re-admitted | 2 | 2 |
| CPU jobs / weighted rows | 5,847 / 6,775 | 778 / 815 |
| Worst single-writer CPU jobs | 1,054 | 196 |
| Rows missed while a copy was pending | 251 | 15 |
| Batches published / forced at request entry | 157 / 7 | 55 / 3 |
| PCIe compute offloads | 0 | 0 |

Transfers use the 1,703,936-byte native expert payload; an exchange incurs a return copy as well. A first visible hit credits its original admitting request, possibly from a later request. The final request is not followed by a synthetic drain. Pending misses and synchronization counts measure exposure, **not** stall time. There is no sampling interval for deterministic replay, no throughput estimate and no counterfactual answer or solve evidence.

## Reproduction

[Offline procedure](../../../research/qwen4/README.md#chronological-admission-replay--public-50). Independent execution of the sealed replay binary reproduced the full payload, decision and input identities. All private routes and request-level receipts remain off GitHub.

| SHA-256 | Value |
|---|---|
| Input journal | `d00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291` |
| Input evidence | `35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e` |
| Native replay | `419fff01b490fa66689f38989ffc4293bfc995e05e53e13b19e8bfea208705b4` |
| Sealed result | `73a95e0db2a0ba6d1c585ba812b9a4586917fd3fff84da873d1da313089ad6b7` |
