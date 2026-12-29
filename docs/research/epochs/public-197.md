# Public 197 · Protect Qwen's resident pages during native qualification

[Issue #197](https://github.com/arathi-research/infer-engine/issues/197) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/177c6f20e58006fa223826a810d15e5d067b5907) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52624148284) · [Release](https://github.com/arathi-research/infer-engine/issues/197#issuecomment-8201511904)

**Functional pass, timing blocked.** The native worker reproduced all four responses byte for byte. The host read four swap pages outside the terminal and outside the worker phase. The rule covers the full window, so there is no qualified speed result. Keep the 256K serving preset.

## A larger reserve without losing loaded weights

[Public 195](public-195.md) could not hold its reserve under real traffic. Its unused ticket was not reopened. The new, separately bound study took an exclusive switch lease, authenticated the idle worker and pinned both read-only file identities. Cache residency alone cannot identify what the worker is actually using. Two observations compared file cache residency with the worker's page-table status bits. One contiguous 2 MiB-aligned extent was cached but had no present or special entries on either observation. Selection excludes the file tail and leaves at least 2 MiB to the edges of the hole. Only this extent received file-specific discard advice. No process memory contents, host cache flush, group reclaim, service policy change or model edits.

| Observation | Before preparation | After preparation |
|---|---:|---:|
| Immediately free RAM | 1,420.0 MiB | 3,392.4 MiB |
| First live weight, present pages | 4,152,859 | 4,152,859 |
| Second live weight, present pages | 2,808,572 | 2,808,572 |

All 514,560 selected 4 KiB pages (2,010 MiB) left file cache. The complete present-page vectors matched after advice, not just their sizes. Host free RAM is a separate, concurrent measurement. No swap-outs, direct or background scans, or OOM kills during preparation. This is a one-time cache state, not permanent memory savings or evidence of faster loading. The five-second admission interval began at 3,390 MiB and ended at 3,438 MiB free, with over 33 GiB available and unchanged pressure counters.

## Native run and scope of the veto

One RTX 3090 worker, same executable and 30 pinned inputs as [#191](public-191.md). IQ4_XS 40 layers, 262,144-token capacity, K8V4, 4,096 GPU expert slots, 13 CPU workers, no draft. Short A, independent B, repeat A and one-token limit A: 56/61/56/56 input tokens and 6/3/6/1 visible output tokens, three stops then length. Exit 0; all 512 response bytes identical to [#189](public-189.md). This is not a long-context benchmark.

- The first host interval with activity recorded one swap-in **before** the first outgoing drain sample. The last such interval recorded three **after** the final native drain sample.
- Both ten-sample drains and all six worker samples had identical host swap counters throughout. The worker had zero swap charges, swap-ins, swap-outs and OOM events. Its lowest sampled available host memory was 57.04 GiB and lowest sampled free GPU memory was 11,956 MiB.
- The 54 host intervals reconciled to four incoming pages (16 KiB), zero outgoing; zero terminal, four outside and zero unknown. No direct or background page scans or OOM kills through the verified public answer. The wider service census is not synchronized to these intervals; it cannot assign those four pages to individual services.

## Independent observation after public return

A separate passive 60-second observation took 121 counter snapshots. All 120 intervals reconciled without boundary skew or identity change. One additional host page came in; root, system slice and the remote-network service each advanced by one in the same interval. These are nested counters for **one** page, not three. The user slice, terminal and monitored observability services were flat. This establishes that ordinary background activity can trip the host rule. It does not identify the reader of the earlier four pages. No service restart or swap policy change was attempted to force a clean score.

## Decision and handback

The ledger charged 55.499 s and closed rejected/restored. Full verification took 58.421 s from the start of the interruption, under the 420 s cap. These are operational bounds, not model timings. No passing decision, resampling, throughput claim or deployment. The controller authenticated the replacement worker and picker, correct known public reply and stop, and fresh monitoring collectors. Independent checks confirmed one GPU owner, one idle 262,144-token slot, a released lane and eight synchronized files. 190 focused tests passed.

| Private proof | SHA-256 |
|---|---|
| Frozen plan (canonical) | `b82aa6d6505248df5744da3b1bdc0f2f76e04a0d1f569af8793d27df39047335` |
| Native binary | `04f0106bee80caf0ecda74fb0004156b8fdcc90b4a71c19f652a16cd62641eb1` |
| Preparation | `c53610af2cc38cddfaf4466de077fb0dc5188bcd2a1fd0e0e5b12f2f3e9a9c94` |
| Admission | `20b949f40ee0cb0124a79747fb681832314b67919968a76c4b5ce394ed5ee9d4` |
| Interruption ledger | `360d7491d6fc535c749fe16bc153511aa9f65ab82b22fc3074c52fb138d4585d` |
| Response bytes | `bbc108612fd6ed77aa57694ca17d382787eaac19eb206cd0a04099b87b31b538` |
| Host guard | `2695cdde8a26654e898ae966ee2b0fc3373e5c57f3f82481566e05fe958e1437` |
| Scope attribution | `d27c864f3b68ec7cc973107b03a2c52b3470f97c7b65adefdaf63305045122f3` |
| Worker safety | `cd3b8e63c04a755652c5350189f85b1704707188adcf36720c66108b00f3a65a` |
| Final counters | `ce718db2f04e37358a7890a6c86a5335f631cba46296695380078acb5708508e` |
| Verified public return | `b79e2bd924ff208b47b7d5669b6d795f62e17ede8ab78595364aba9140a3652a` |
| Separate passive observation | `881c35e049a86c63fdc89b3d44cebf10c8d3724f28217ad03fce59b099fbea69` |
