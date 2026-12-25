# Historical long-context profiles: RTX 2070

> This is the September 2026 Qwen2.5 setup, not the infer operator guide.
> For Qwen4 use [the preset catalog](../qualified/presets.md) and
> [guarded switch](switching.md).

Capacity guide for the RTX 2070 + ~30 GiB RAM box. Measured numbers live in [`context-ladder.md`](./context-ladder.md). Speculative coding speedup lives in [`speculative-gates.md`](./speculative-gates.md).

## Profile trade-offs on the 2070

| Need | Profile | Expectation |
|---|---|---|
| Everyday Cursor / coding, ≤32k | **`daily`** | ~58–60 tok/s short bench; original default |
| Coding and want draft speculation | **`daily-spec`** | Same 32k window; ~+20% gen on **code-shaped** prompts; ~6800 MiB idle; unstructured prose can be *slower* |
| One big needle / file dump ~32–64k | **`long-gpu`** | 64k Q8 GPU + YaRN×2; needle PASS; ~26 tok/s at ~41k |
| Must have ≥128k usable | **`long-ram`** | 128k Q8 in host RAM + YaRN×4; needle PASS; **~5.6 tok/s** at ~41k on i7-6700 |

The original router used these Cursor IDs, not the names of the GGUFs
served by llama.cpp:

| Model id | Profile |
|---|---|
| `gpt-4o-mini` | `daily` |
| `gpt-4o-mini-spec` | `daily-spec` |
| `gpt-4o-mini-long` | `long-gpu` |
| `gpt-4o-mini-long-ram` | `long-ram` |

## Closed experiments

| Idea | Status | Why |
|---|---|---|
| long-ram BATCH/UBATCH/KV-quant/FA/NGL autoresearch | **Exhausted** | 8 iterations → `NO_IMPROVEMENT` ([results](../legacy/autoresearch-result.md)) |
| Custom hot/warm PCIe KV pager | **NO-GO** | Gen3 H2D ceiling; see `ninfer-2070/docs/kv-pager-spike.md` |
| Greenfield GEMM / replace llama-server | **NO-GO / parked** | `ninfer-2070/docs/PARKED.md` |
| 128k Q4 GPU as ops profile | **Rejected** | Allocates; **fails needle** |

At the ~41K needle, `long-gpu` generated roughly 4–5× faster than
`long-ram`. Moving KV to host RAM bought capacity rather than speed.
The old profile scripts restored `daily`, not the current Qwen4 preset.
