# Qwen4 coding measurements on the serving host

For one session use **`qwen4-256k`**. Choose `qwen4-duo` or `qwen4-coder`
only when independent workers matter more than a single long context.
See the [preset catalog](presets.md) and [OMP setup](../ops/tailscale-omp.md).

The results below are **historical** RTX 3090 measurements. They describe the
tested configurations, not a fresh benchmark of the `picker-qwen4-boot-256k-v1`
release. The sealed 256K recipe now uses the Dec 7 MTP draft converted to
`Q4_0`. The earlier 256K arm name alone does not identify those draft bytes.

## One long session

The earlier `qwen4-strata-256k` arm was
`mtp1-sp4-kvk8v4-vr2048-pw13-pleram`. Prompt length and workload change both
time to first token (TTFT) and generation speed.

| Probe | Result |
|---|---|
| Short generation | 289.6 tok/s code (283.8 median), 200.4 tok/s prose; 226 ms median TTFT |
| Prefill | 3,322 tok/s at 4K, 3,794 at 32K, 3,639 at 128K and 3,309 at 250K |
| 250K needle | Exact match in 75.6 s |
| Memory | 1,923 MiB free VRAM, zero cgroup swap |
| Separate context-retention run, 240,981-token synthetic repository | 73.61 s TTFT, **210.77 tok/s** decode |

The ~321 tok/s figure from the [context-retention comparison](rejection-log.md)
was for short code, not near-full context. A needle checks retrieval at a
specific depth; it is not evidence that every turn of a long session will
be remembered.

## Shorter sessions and parallel workers

These Strata `UD-IQ4_XS` tests used native MTP. **Solo** means one active
stream; **aggregate** is combined throughput across simultaneous streams.
Per-agent measurements are reported separately, not calculated by dividing
the aggregate.

| Preset | Solo code, tok/s | Aggregate code, tok/s | Per agent, tok/s | Free VRAM |
|---|---:|---:|---:|---:|
| `qwen4-strata` | 293–301 | — | — | 1,925 MiB |
| `qwen4-strata-2x128k` | 318–327 | 307.4 | 163.2 | 2,017 MiB |
| `qwen4-strata-4x128k` | 298.1 | 303–317 | 83–87 median | 1,815 MiB in soak |

### One 128K slot

`mtp1-sp4-mq4all-kvint8-vr2048-pw13-pleram` scored 164/164 coding and tool
cases, retrieved both 65K and 128K needles and supported all four reasoning
efforts in OMP. Prefill measured 3,750 tok/s at 4K, 4,208–4,263 at 32K and
4,024 at 128K. Median TTFT was 213–221 ms.

### Two and four 128K slots

The parallel measurements were recorded for `picker-qwen4-strata-4x128k-v2`
(`release.json` SHA-256 `ab378fa4471550a8d738cf2d78419a27d4f2bd1c80f89662c6e204ba52d42537`).
Both presets scored 152/152 on the parallel coding and tool panel and passed
65K and 128K needles. They used batch MTP, a 16,384-token GPU-resident KV
window, and a host conversation cache for up to eight conversations
(12,288 MiB limit, 8,192 MiB minimum host memory free). Cached conversations
are not additional concurrent slots.

- **Two slots:** `mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2048-pw13-pleram`.
  All 10,240 routed experts were GPU-resident. Combined decode improved
  11.1% over full-VRAM KV (276.8 tok/s; A/B/A noise 1.84%). Solo prose
  reached 238 tok/s. Prefill was 3,766 tok/s at 65K and 3,621 at 128K.
  Median two-stream TTFT was 266 ms; a follow-up reused 12,007 tokens and
  replied in 116 ms. Free host RAM was 39.5 GiB.
- **Four slots:** `mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2304-pw13-pleram`.
  9,588 of 10,240 routed experts were GPU-resident. Solo prose reached
  221.2 tok/s. Four 24K prompts reached 3,432 tok/s aggregate prefill with
  2,103 MiB minimum free VRAM (2,349 MiB idle). Six conversations all hit
  cache on turn two, with no eviction in that test.
- **Shared prefix:** the parallel presets can reuse a leading system message
  of at least 1,024 characters. An explicit `strata_prefix`, `cache_prompt: false`
  or `strata_checkpoint: false` prevents automatic prefix injection. Four
  sibling requests reused 6,804 of 6,835 tokens, with 443 ms median TTFT
  versus 1.999 s for cold warm-up. Both differing-tail checks passed.
- **Four-slot picker check:** four 131,072-token slots served four concurrent
  OMP read tasks, all exact, in 3.78 s wall time versus 14.33 s summed
  individual time. Minima were 1,719 MiB free VRAM and 33.93 GiB available
  host RAM, with zero cgroup swap. Wall time here is not TTFT.

## llama.cpp comparisons

These `llama-b12977` `Q4_K_M` results include trial arms. Selecting a
fallback alias does not select an arbitrary trial arm. In particular,
139–143 tok/s was a tuned MTP result, not the standard 128K fallback.

| Context | Tested arm | Code, tok/s | 32K prefill, tok/s | Median TTFT | Min free VRAM |
|---|---|---:|---:|---:|---:|
| 128K | `e4-t13-u256` | 101–103 | — | 339 ms | 2,831 MiB |
| 128K | `e6-t8-u512-p1-d2` (MTP) | 139–143 | 2,376–2,381 | 396–418 ms | 1,953 MiB |
| 128K | `e2-t8-u512-p1` | 112–113 | 2,946 | 273 ms | 1,645 MiB |
| 256K | `e6-t13-u512-c262144-kvq8q4` | 93–95 | 2,505 | 373 ms | 2,097 MiB |

The `Q4_K_M` (~36 GB) and `UD-IQ4_XS` (~32 GB) comparisons both passed
164/164 coding and tool cases and the long-context needles. Those checks do
not establish that one quant is universally more accurate.
