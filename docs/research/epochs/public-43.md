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
