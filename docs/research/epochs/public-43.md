# Public 43 · Change expert residency without adding VRAM

[Protocol #43](https://github.com/arathi-research/infer-engine/issues/43) · [Capture](public-37.md) · [Numerical risk](public-42.md) · [Decision gate #46](https://github.com/arathi-research/infer-engine/issues/46)

## Design

CPU-only replay of the original 22 coding requests. Verify the complete
40 × 256 native STRP permutation and inverse table, 9,400 resident ranks,
recorded flags, original worker release, request boundaries and hit counts.
A physical dispatch is one expert in one layer group. A width-12 layer
uses two separate groups of six. Count distinct dispatches, total token
rows on those dispatches and physical groups with any CPU work separately.

Fit on the first 16 writers only. Within each layer, pair the most frequently
dispatched nonresidents with the least frequently dispatched residents.
Break ties by the prior ranking, prefer the better-ranked entrant and evict
the worse-ranked resident. Require a strict improvement, at least two
training dispatches per entrant and at most two swaps per layer. Keep
capacity fixed per layer. No adaptive fetching or minimum-one.

Screen on the six later transfers, held out from fitting, not new benchmarks.
Require at least 5% fewer distinct misses overall, none worse, at least
four strictly better, and no increase in total missed rows or CPU-active
groups. Veto any change in residency on the recorded warm prompt or decode.
Startup and tool records are excluded from ranking and scoring. Fixed
routes cannot predict the actual trajectory after a placement change.

## Result · control rejected before fitting

The original profile was the correct file. Its inverse table and byte
round trip passed. Its first 9,400 pairs explained all 10,225 recorded
dispatch flags before the writers, including both warm-up regions. They
also explained the first 1,176 writer dispatches. **Writer 1, dispatch
1,177** (one-based across physical groups) was a recorded miss for a pair
inside that resident set. A separate direct traversal of the native file
found the same contradiction. This was the first observation of that pair,
so that observation alone does not establish a transition.

The control has a fixed **capacity**, not fixed **membership**. Its native
log reports a 10.15 GiB page-locked expert pool with adaptive exchanges
and synchronized eviction visibility. The route dump consults the current
residency table before the PCIe split, not the startup file. In the
recorded engine, see `src/core/expert_source.cpp:5600` and
`src/program/generate.cpp:15479` under `engine/` at `3c7556d8`.

The [registered stop](https://github.com/arathi-research/infer-engine/issues/43#issuecomment-8109027647)
applies. No ranking was fitted, no transfer score exists and no new profile
was written. In particular **do not** compare misses from a fixed candidate
against the adaptive 7,110 dispatch misses or 8,157 missed rows. The
[final gate](https://github.com/arathi-research/infer-engine/issues/46)
must stay closed. No reservation, request, model change or deployment.

## Reproduction

[Source](https://github.com/arathi-research/infer-engine/commit/32475a947aaaefdaa8b15f31dfefad28d8de423b) · [Offline command](../../../research/qwen4/README.md)

The CLI exits 1 with no score. The rejection record and proof bind the
reason, independent witness and original receipts; this is **not** JSON from
a successful evaluation. Capture, profile and campaign files were unchanged.

| Binding | SHA-256 |
|---|---|
| Capture | `70ef31cfaee8fcaf23bf211cf9745855357ffe4434d0c5153a2bb244ae71561b` |
| Profile | `2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c` |
| Rejection | `451a90a953f375c6d9e8cbccbe1b5c2af79d7630d239d20c4cb27b30540cfbd5` |
| Private proof | `dcbdafa43e3a4cf75bdf8837ff70613e8001ab28d88b199636f90f3090727325` |
