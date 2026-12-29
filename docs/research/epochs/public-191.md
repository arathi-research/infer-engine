# Public 191 · Does scoped swap prevention give native Qwen4 a clean window?

**Qualification: blocked.** [Issue #191](https://github.com/arathi-research/infer-engine/issues/191) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/cec3b29cc96bd8c002849f130b18fc0f167d0777) · [Release note](https://github.com/arathi-research/infer-engine/issues/191#issuecomment-8198257073)

The native binary reproduced all four results from [#189](public-189.md) exactly. The host read three pages from swap. The native worker read none. This is a functional result, not a valid performance comparison. Keep the existing Qwen4 256K serving preset.

## Fixed workload and observed results

One new single-use reservation, not a retry of the original journal. The terminal scope had a runtime limit of zero for **new** swap charges. It still had about 431 MiB charged at admission. This limit neither reloads old pages nor restricts unrelated scopes. No change to the worker or host paging policy.

The same RTX 3090, IQ4_XS native 40-layer pack, K8V4, 262,144-token capacity, 4,096 GPU expert slots, 13 CPU workers and no draft. Bound the 30 input files by digest, including the original executable, requests and model assets. Verified token IDs, arguments and the prior restored service and router. One process handled A, B, repeat A, and A with a one-token ceiling. These are short generation checks, **not** a long-prompt test.

| Observation | #189 | #191 |
| --- | ---: | ---: |
| Exact results | 4/4 | 4/4 |
| Host samples | 52 | 53 |
| Host swap read | 4 KiB | 12 KiB |
| Host swap written | 0 | 0 |
| Worker swap read or written | 0 | 0 |
| Host OOM kills | 0 | 0 |

The 512 output bytes matched the original byte for byte. Prompt lengths were 56, 61, 56, 56; visible reply lengths were 6, 3, 6, 1. The first three stopped at token 248046. The last emitted the expected first token and stopped on length. Exit status 0. Across five worker observations, minimum available host memory was 57.28 GiB and minimum free GPU memory was 11,956 MiB. Both ten-sample drains passed.

## Where the comparison failed

Host swap-in count was flat through the outgoing service drain and first native running sample. It rose by one before the next running sample, stayed there through the ten worker drain samples, and rose by two more by the final host observation. The worker cgroup had zero swap use, swap-ins, swap-outs and OOMs throughout. Timing alone does not identify a process. A later terminal counter covered a longer interval than the host window and cannot attribute those reads.

The 420-second cap reserved 180 seconds for return. The interruption ledger charged **54.980 seconds** and closed rejected/restored. This includes switching; it is not model latency. The worker clock covered model load through receipt of all four responses after CUDA setup. Neither window qualifies for reporting generation time, speedup or a treatment effect. One observation per condition cannot establish whether the limit helped or hurt.

## Service return and evidence

The worker and picker restarted. Both collectors returned with new invocations. The known public answer passed, but the controller could not prove an idle slot immediately afterward with clients reconnecting. No passing decision or final controller verification was written. Separate checks after traffic drained authenticated the installed files, live executable and arguments, same post-return service and picker, correct public content, usage and stop, both collectors, one idle 256K slot, one GPU process and a released lane. No deployment or second trial.

After the run the recorder was changed to save the terminal counter **before** the public idle check, while always performing recovery if recording fails. This does not reconstruct the missing sample. A future attribution experiment needs synchronized per-scope counters over the host interval, including the return, rather than a wider before/after delta.

| Private evidence | SHA-256 |
| --- | --- |
| Plan | `df284f9bf36703b0a0fb06672b7258cc68aaffa343470677b6a6b7ebbc59be15` |
| Native executable | `04f0106bee80caf0ecda74fb0004156b8fdcc90b4a71c19f652a16cd62641eb1` |
| Ledger | `3f843d6dac6f2b10e6f22ea7a37f1f57d058a9c2ee4514780712ab588a6d4fdf` |
| Host paging | `ac22a137a47d0fcbea62ee5c5bc8dab1ee02c85119167cd104a98d9572517d78` |
| Worker samples | `ca5b6fbf61bb04ecbe369ac17eed95549d5d7c92b4ef60a0633f3d806529c688` |
| Worker bytes | `bbc108612fd6ed77aa57694ca17d382787eaac19eb206cd0a04099b87b31b538` |
| Worker drain | `b287ddc7c8072f26cc589519a634d5e0f1ea671c2ac82bbe484f8169f980b833` |
| Stock owner return | `fc45af429360a559941203621bcd6394ea9537c80fcb2b158d246963f14a3ab5` |
| Collector return | `5a39cdb4462ed8415106218ff7708552d761a0838771375c0d9ba4ad43f9c12b` |
| Independent post-answer check | `3276d3b432f8c0b5c9f1004915e0c63d2c37daff28a680264ba3d013e90aaccf` |
