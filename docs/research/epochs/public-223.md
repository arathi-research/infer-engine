# Public 223 · Diagnose native answer drift at equal history

[Issue #223](https://github.com/arathi-research/infer-engine/issues/223) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/649a8d0a2bb5dc43072a8494c813b2910da863b8) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52832730898) · [Lock](https://github.com/arathi-research/infer-engine/issues/223#issuecomment-8233615569) · [Reservation](https://github.com/arathi-research/infer-engine/issues/223#issuecomment-8233632254) · [Release](https://github.com/arathi-research/infer-engine/issues/223#issuecomment-8233699545)

**Blocked after one of four processes.** The 4,096-slot control completed three cold saves and three restores. All six matched the historical token IDs from [#221](public-221.md) through the disputed choice. The captured suffix, final verifier row and top-two witness matched within each cold/restored pair. This supports repeatability **within this process**. There is no 8,192-slot observation, independent repeat, quality grade, latency or throughput result here.

## Why the panel stopped

The second project introduced a second retained image without a reset. The checker compared the whole-store charge to one image. It rejected the drained process before B1. The native cache did not exceed its 512 MiB limit.

| Request in #221 | Prompt tokens | Prefix cut | Matched output tokens, including disputed choice | Image bytes | Total retained bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 700 | 512 | 30 | 71,002,152 | 71,021,520 |
| 2 | 1,053 | 744 | 61 | 73,192,232 | 144,234,046 |
| 10 | 727 | 512 | 56 | 71,002,152 | 144,234,046 |

The last save replaces the first project's identical shared prefix, not its private continuation. [The offline correction](https://github.com/arathi-research/infer-engine/commit/b443bc8cab33a926be1181964f26294ba7ae7dbd) checks each entry's contribution, including metadata and token storage, and rejects dropping a project or charging a replacement twice. The original ledger remains rejected. No panel or successful decision was written retrospectively. The [read-only review](../../../research/qwen4/native_release_prefix.py) binds the first attempt, capture, return, host observations, exact token histories, route words and fixed allocation fences:

```bash
python3 -B research/qwen4/native_release_prefix.py --run "$RUN223"
```

## Scope and return

RTX 3090, i7-14700, 64 GiB host, Qwen4 35B-A3B IQ4_XS, 13 CPU workers, one K8V4 session with 262,144-token capacity, full greedy head. The diagnostic publishes mapped inputs on every layer and uses explicit commits. It fingerprints the first token of selected windows, not every activation or every step. No draft, batching, listener or user requests. The instrumented executable reproduced byte for byte. It is not a serving build.

The 33 worker observations had minima of 11,922 MiB free VRAM and 55.586 GiB available RAM. All 77 host samples were clean, without swap, reclaim or OOM deltas. One admission; original worker, router, both collectors, authenticated answer and idle coordinator verified by 81.775 s. The controller and sealed 256K serving configuration were unchanged on return. After correction, 332 targeted portable tests and 148 overlapping host tests passed, including separate replays of six earlier tickets and the pressure rejection. The captured A1 read-only review also rejected altered retention counts and a different cut.

[The separate follow-up](https://github.com/arathi-research/infer-engine/issues/227) can take only B1, B2 and A2 on the same boot, subject to a new reservation and this exact prefix. Never repeat the original control or treat the two windows as a continuous timing bracket.

| Evidence | SHA-256 |
| --- | --- |
| Instrumented worker | `d6ccbf74244d008c9157b283c9bb6918c599934b0358a151fc05c1f3a3a29e7e` |
| Frozen plan | `c5637646469f15fe787b29f49ad942a0cf7f1fbacd8e2a7fe3fc51a50c2243a5` |
| Sole capture | `7648327f42798ba1317017bd2283cf90f647a3286eb62364c94e27e5108833b6` |
| Return | `2f334ac344a3df96366e6f203cf5fc827e09764f3a22629fb341210630518323` |
| Reviewed prefix | `bc450d38d617238e7a9dd24e832d568e05c7351f8bd51ba345e500d1bcff742d` |
