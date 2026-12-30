# Public 227 · Control repeatability after a placement change

[Issue #227](https://github.com/arathi-research/infer-engine/issues/227) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/bcd5bea745773bbcabe71964e341a5149eb7b4d5) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52835146440) · [Lock](https://github.com/arathi-research/infer-engine/issues/227#issuecomment-8233955839) · [Reservation](https://github.com/arathi-research/infer-engine/issues/227#issuecomment-8233974604) · [Release](https://github.com/arathi-research/infer-engine/issues/227#issuecomment-8234052429)

**Blocked by a host swap read during B2.** Retain 4,096 slots for native research and the original 256K serving preset. No qualified placement result, speed claim, code grade or deployment. Neither the new window nor [the previous rejected one](public-223.md) is eligible to run again.

## What repeated

The [controller](../../../research/qwen4/native_tail_plan.py) authenticated the old A1 and its handback. Only B1, B2 and A2 ran here: two 8,192-slot workers followed by a fresh 4,096-slot control. All used the identical diagnostic binary, ranked profile, prompts, token IDs, checkpoint cuts and generation caps. Each process answered three requests twice, cold and restored. At a fixed placement all matched their historical winners, and the sampled suffix, final state and leading two scores agreed after restoration and across processes. The final control ran entirely after the pressure event. Both 4,096 controls are repeatable on these cases; the comparison as a whole failed its independent host gate.

The following are **unqualified observations** from the sealed rows, not optimization results. The [reader](../../../research/qwen4/native_release_oracle.py) checks the shared generated history through the token before the first difference. In each case the same two leading tokens changed order. Margins are first score minus second; positions and layers are zero-based.

| Request in #221 | Output position | 4,096 margin | 8,192 margin | First differing ordered expert layer: initial / suffix / final |
| --- | ---: | ---: | ---: | --- |
| 8 | 29 | 1.079960 | 0.340563 | 1 / 1 / 4 |
| 2 | 60 | 0.386862 | 0.214825 | 1 / 2 / 7 |
| 10 | 55 | 0.003698 | 1.856012 | 1 / 1 / 4 |

Across maps, every sampled window first showed an expert changing residency at layer 0 and a different first-row input fingerprint at layer 1. Residency is not an expert ID. The probe samples only three windows and forces full publication and explicit commit. These observations neither isolate a particular arithmetic operation nor imply that a changed answer is worse. They give no evidence that simply reloading a checkpoint changes these predictions.

## Return and reproducibility

The host recorded one 4 KiB swap read in the terminal group, no writes, no direct or background reclaim and no OOM. The member set changed in that interval, so the trace cannot identify a process. All three native cgroups had swap disabled and no swap events. Across 83 worker samples, the minimum free VRAM was 5,266 MiB and the minimum available RAM was 55.622 GiB. The host observer covered 127 intervals. Fresh worker, router, both collectors, authenticated original answer and idle coordinator were verified by 132.762 s. A clean service return does not erase the warning.

308 scoped portable tests and 148 overlapping host tests passed. Replayed the earlier decisions, the rejected A1 review and this decision without a GPU grant. Offline replay verifies both source directories and deliberately withholds the qualified cases on `return_review`.

```bash
python3 -B research/qwen4/run_native_tail.py replay --run "$RUN227" \
  --decision-sha256 3309480478aa4813fd52665df5ebff8d243708470d66c26b821b53043313a988
```

| Evidence | SHA-256 |
| --- | --- |
| Diagnostic executable | `d6ccbf74244d008c9157b283c9bb6918c599934b0358a151fc05c1f3a3a29e7e` |
| Reviewed A1 prefix | `bc450d38d617238e7a9dd24e832d568e05c7351f8bd51ba345e500d1bcff742d` |
| Frozen continuation | `89cbb609951afbea851d35648ef5b3a038e4c4a45923fc423eeee424386f5983` |
| B1, B2, A2 panel | `d67485fd3d2d74c03f626676376687d9ad9af48ba57801512e2a80106b6f4fe6` |
| Handback proof | `ed00e3a4d2945141fce14e3f5f765ba08307b7bdd668b1062cd6194e79a8bc89` |
