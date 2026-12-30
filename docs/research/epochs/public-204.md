# Public 204 · Static expert residency exposure, not live sizing

[Issue #204](https://github.com/arathi-research/infer-engine/issues/204) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/cad6565ec41b5cb369ce6ee50e571a7e32e2eeb3) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52667161691) · [Registration](https://github.com/arathi-research/infer-engine/issues/204#issuecomment-8207845197) · [Disposition](https://github.com/arathi-research/infer-engine/issues/204#issuecomment-8208064785)

**Retain explicit placement and the existing 4,096-slot default.** The offline replay shows less CPU work eligibility with larger fixed maps, but does not establish a safe live size or a throughput improvement. The [#203](public-203.md) score gate failed, so the registered live comparison and long-context growth did not run.

## Offline exposure

The authenticated [#201](public-201.md) native history contains five requests, including one unforced repair, with a longest prompt of 1,036 tokens. Four identical histories were verified and counted once, not as independent samples. One static ranking was checked against the frozen expert identities. Across 245 committed verifier windows, 1,337 token inputs × 40 layers × 8 expert choices give 427,840 route entries, 9,800 layer-windows and 256,240 distinct window/layer/expert groups. Independent A2 decoding of the raw route words and set membership corroborated the counts.

All capacities use a uniform 1,703,936-byte physical expert stride: IQ4_XS gate/up and Q4_K down. The intermediate 8,192 is illustrative; 9,350 is the policy ceiling, not a measured auto-selected capacity. Slab charge is rounded to 2 MiB pages.

| Fixed slots | Slab MiB | Rounded MiB | CPU rows (% of routes) | CPU groups | CPU windows | CPU layer-windows | Worst layer-window groups / rows |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 6,656 | 6,656 | 260,315 (60.8440%) | 156,739 | 245 | 9,797 | 42 / 63 |
| 8,192 | 13,312 | 13,312 | 89,105 (20.8267%) | 53,077 | 245 | 9,250 | 18 / 32 |
| 9,350 | 15,193.75 | 15,194 | 37,494 (8.7636%) | 22,444 | 245 | 7,883 | 11 / 25 |

Every window still has CPU work at every capacity. These are fixed-map exposure counts under unchanged recorded routes, not transfer traffic, production placement, headroom, solve quality, or speed. A different live placement can change numerical results and routing; this short history does not establish long-context coverage.

## Sizing controls and stop

The research option `--expert-slots auto` is opt-in; explicit 4,096 remains the default. Sizing after model, positional and KV allocations accounts for pinned and pageable host memory, lazy graphs, batched workspace when applicable, the page-rounded slab and 13 pinned CPU workers. It caps at 9,350 slots, reserves 2,048 MiB GPU memory above a 1,536 MiB hard floor and 8 GiB host RAM. Memory is sampled after expert allocation, verifier allocation and request fences; unavailable or insufficient capacity rejects without retry. Tests cover page and byte edges, overflow, mixed host memory, phase guards, and altered ranking, flags and order.

Portable checks covered 1,126 Python tests and 141 host tests, native CPU and full-head checks, trace bridging, real CLI pregrants, tokenizer parity on 10 chat and 3 raw inputs, and project parity on 14 prompts including three labelled controls plus six isolated checks. All three executables reproduced. The linked Research run checked the measured revision.

The preregistered live sequence required #203 correctness first, then matched recall, stop and repair checks at fixed and selected capacity before 32K, 128K and near-256K single-session retrieval. Its separate one-shot window was capped at 1,800 seconds including 180 seconds for restoration, with a verified predecessor and checked draft; unsafe or inconsistent results stop the sequence. #203 failed its differential score check, so no device grant, live capacity comparison, growth, new device minima, paging measurement or solve claim was made here. N4 used no GPU or lane. The original 256K model selection was independently reattested after #203; no deployment changed.

| Private proof | SHA-256 |
|---|---|
| Reproduced regular executable | `296c2daafb0405a27c9d642d9413adfcc3d3cc079c536b424fe902f8510ce7aa` |
| Authenticated #201 plan | `d92388015bba553945af49d7f17ec6c86a8e7478117f87a407ba19a0b69c506e` |
| #201 result | `9775dae9835896fee3ea1e086a6cb7561994a477fc9074fecb91fc249f3a8ea3` |
