# Public 84 · Isolated RTX 3090 whole-graph comparison

**Keep the single-kernel packed DP4A graph.** In this [registered comparison](https://github.com/arathi-research/infer-engine/issues/84), neither split won any of the 48 direct triplets against stock. At N512, aligning the scale loads saved 10.46% versus the original split, but the complete aligned graph still took 42.31% longer than stock. At N8192 it took 88.57% longer. The alignment improvement is real on the smaller split graph, not a reason to replace the stock graph.

## Complete CUDA event timings

T6, K2048, SM86. Each row is an independent A/B/A comparison: median µs per whole graph, including both producer and join for the split variants. Time change is relative to the faster control median; positive means **slower**. Speed ratio is the faster control divided by the candidate. A win requires beating both controls in the same triplet.

| N | Candidate vs control | A first | B | A last | Time change | Speed ratio (paired 95% interval) | Wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Aligned vs stock | 6.570 | 9.347 | 6.568 | +42.31% | 0.7027 (0.7004–0.7035) | 0/12 |
| 8192 | Aligned vs stock | 30.468 | 57.452 | 30.528 | +88.57% | 0.5303 (0.5292–0.5311) | 0/12 |
| 512 | Original split vs stock | 6.588 | 10.444 | 6.574 | +58.86% | 0.6295 (0.6282–0.6303) | 0/12 |
| 8192 | Original split vs stock | 30.523 | 56.211 | 30.500 | +84.30% | 0.5426 (0.5413–0.5448) | 0/12 |
| 512 | Aligned vs original split | 10.448 | 9.355 | 10.456 | −10.46% | 1.1168 (1.1150–1.1190) | 12/12 |
| 8192 | Aligned vs original split | 56.000 | 57.491 | 56.011 | +2.66% | 0.9741 (0.9715–0.9752) | 0/12 |

Only aligned versus original split met the rule: at least 5% less time at N512, speed ratio beyond control drift and lower confidence bound above one, and no more than 3% loss at N8192. Intervals use 10,000 paired triplet resamples (seed 173). Timing the whole graph does not isolate the cost of the join or scratch traffic. These synthetic projection measurements do not measure chat throughput.

## Isolation and checks

- The [controller](../../../research/qwen4/deep256_campaign_scale.py) authenticated the old stopped [public 80](public-80.md) evidence and the separately recovered worker. No old timing, permit or budget was reused. The first offline compile produced a different driver object and was rejected before GPU admission. The [build](../../../research/qwen4/deep256_scale_events.py) relinked the sealed original driver object, the [public 75](public-75.md) split objects and the installed stock control. The resulting event executable matched the approved binary byte for byte.
- The first transient ran the parity-only executable. All three paths matched the oracle bit for bit at both shapes, including split partials where applicable. Dispatch, guards, both poisons and immutable inputs passed. The second transient repeated parity before timing on eight N512 allocations (8,912,896 weight bytes) and one N8192 allocation (17,825,792 bytes), each rotation larger than L2.
- Each shape used 32 warmups per arm, 12 rounds rotating all three contrasts, and 128 calls per event interval. All 72 triplets completed: **27,648 timed graph calls**, 0.739 s of CUDA event time. The 60.53 s reservation included independent drains and verified stock return within the 420 s cap. Both units exited cleanly and each passed ten clean release samples.
- The public listener was closed for the probes. The polling collectors paused for 62.25 s with bounded recovery and restarted with new invocations. Host swap-in and swap-out were both zero; no paging warning or violation. The original 262,144-token solo profile returned with a fresh worker, no worker swap or OOM, both authenticated APIs and all seven services healthy, and no remaining trial unit, recovery timer or claim. No serving changes.
- [Measured source](https://github.com/arathi-research/infer-engine/commit/3089d3a993c2cbf81fb6f8cdba23c5add4f683ca) · [CI](https://github.com/arathi-research/infer-engine/actions/runs/52375214303). All 86 scoped portable tests and 61 host/controller tests passed. Historical stop replay still rejected scoring and changed hashes. Offline replay of the new sealed evidence matched the measured result byte for byte.

| Private evidence | SHA-256 |
| --- | --- |
| Build | `1219f183c560b8a30a3a5f669d52fadb79e7ad89cbd31718181d0bacd503de1d` |
| Parity executable | `ff04139f3627c434ea1e8a4e81027bcb818345cf89281802ef3441e63923ffba` |
| Event executable | `f255872daee1f9d46d78fbf2abb048ed3f7c7a54eccd1c08a03b849355f72ea5` |
| Frozen plan | `30068f4a61dafb43556a25cccbe1758ba430a196020f45193ddce4a660f9e7ab` |
| Parity frame | `02b1d0b201295313c1056cc70f16b03a2c38e3bc977bb4dfd46f2e26c0b61887` |
| Event frame | `3d506934c773fc82d76a9c6ee18e4848922855d5444bbf6570b4ef6751abe02e` |
| Reservation journal | `46ca8bf82e422cfba243ae026f3ab5fb3c01e334abb702874600ea3a97e2eec6` |
| Replay evidence | `26479acacc48cfed8611f189906beb98f5d1f5cb4739e4f32ca6368b5744792f` |
| Decision | `349e6e1127101d85021a7a400b1cc9830d23493e81b5d2b306559816533c2df9` |
