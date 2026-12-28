# Public 80 · RTX 3090 split-K16 whole graphs

**Device parity passed. Speed comparison blocked.** [Issue #80](https://github.com/arathi-research/infer-engine/issues/80) tested the [original split](public-69.md) and [aligned producer](public-75.md) against the installed packed DP4A graph. Both produced identical output bits on both fixtures. An established router connection prevented the final in-window return check. No latency, speed ranking, crossover or deployment is claimed.

## What ran

[Measured revision](https://github.com/arathi-research/infer-engine/commit/264f1cce9ead34d50a13f1e151ba8c8617cc6418) · [draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52366319274) · [registration](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8160953120).

The sealed parity probe ran first on SM86 (82 SMs). For T=6, K=2048 it verified the stock one-node graph and each two-node producer → join graph, including symbols, launch geometry and dependencies. The fixtures are synthetic projections, not prompts or user requests. T is not a slot count.

| N | Output cells per arm, two poisons | Scratch cells per producer, two poisons | Mismatches |
|---:|---:|---:|---:|
| 512 | 6,144 | 24,576 | 0 |
| 8,192 | 98,304 | 393,216 | 0 |

Both candidates matched stock and the host oracle. Both producers matched the scratch oracle and each other. Stock left scratch untouched. Guards and immutable inputs passed. These counts cover the first probe only; the two fills exercise the same data, not independent prompts.

Only then did the [event probe](../../../research/qwen4/deep256_scale_probe.cu) repeat parity across eight N512 allocations and one N8192 allocation (8,912,896 and 17,825,792 weight bytes respectively). All nine passed. The schedule included 32 warmups per graph and shape, then 12 rounds rotating stock/original, stock/aligned and original/aligned. Each shape recorded 36 A/B/A triplets × 3 intervals × 128 calls, for 27,648 whole-graph calls total excluding warmups. The count proves schedule completion, not a speedup. The primary comparison was aligned versus stock at N512, with N8192 as the loss guard. The timing gate was never reached.

## Why the result is blocked

An earlier [preflight](https://github.com/arathi-research/infer-engine/issues/80#issuecomment-8161472734) yielded before reservation. The [single admitted window](https://github.com/arathi-research/infer-engine/issues/80#issuecomment-8161485068) charged 58.207 s. Both units exited cleanly. The outgoing worker and both probes each passed ten release samples. The host observer recorded 59 samples, zero swap traffic and no OOM. After the worker and router restarted, an established connection on `:8090` failed the strict client inventory while the exclusive lease was still held. Its origin is unknown. This was not a numerical failure or the earlier [post-unlock race](public-53.md).

The terminal journal says `unsafe`, `restored=false`. There is no in-window restoration receipt, verification receipt or accepted decision. A [separate operational check](https://github.com/arathi-research/infer-engine/issues/80#issuecomment-8161567132) confirmed the original Qwen4 262,144-token profile, sealed binary, fresh worker and router, warmup, authenticated APIs, picker, monitoring and no remaining probe. The exact stopped claim was released under both locks. This did not rewrite the journal or renew the ticket.

For future returns only, the [host guard](../../../research/qwen4/deep256_host.py) allows a one-second drain deadline for established, empty-queue router connections after restart. It requires the retained locks, unchanged router and worker, a fresh identity and idle-slot check, and an empty final inventory. Backend traffic, queued bytes, persistent clients, changed ownership and malformed evidence still block. Admission and measurement do not wait out clients. This change is covered offline, not by a repeat live interruption.

## Read-only audit

Use [the stopped reader](../../../research/qwen4/README.md#t6-whole-graph-comparison--public-80) with the original private directory. It verifies the ticket, both journals, graph witnesses, full schedule and drains without returning intervals or invoking the ranking code. Ordinary replay rejects this receipt. The later operational proof is separate from the stopped evidence.

| SHA-256 | Value |
|---|---|
| Parity probe | `ff04139f3627c434ea1e8a4e81027bcb818345cf89281802ef3441e63923ffba` |
| Event probe | `f255872daee1f9d46d78fbf2abb048ed3f7c7a54eccd1c08a03b849355f72ea5` |
| Build | `1a31b8752b75ce255c782d50ae802c1890e216222e8fcc2dd0ae79a6b8af02e4` |
| Plan | `c610e6c1c8fc73f4450a0a89589368bba5514d7c668ea0169a4e1f6914cd8619` |
| Parity payload | `02b1d0b201295313c1056cc70f16b03a2c38e3bc977bb4dfd46f2e26c0b61887` |
| Event payload | `563092a849439cde6b61f5e7fb024134da933d388f60db460e7f4ba33346e4f9` |
| Journal | `2664677c1f4bd28f413a6d0516b84ba2a66c19f13f98ed1de3b6a31468cde3d8` |
| Stopped evidence | `056bc29d17225529423eac359e4a856eafc53b3c9eb25d3e87c585feff30fc18` |
| Operational proof | `eb3be671940502d2b1ad148bf7c5a3699c8300f49ac931ccfa54eb867d1fe635` |
