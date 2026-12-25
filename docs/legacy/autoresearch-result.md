# Autoresearch result

| Field | Value |
|---|---|
| OUTCOME | `NO_IMPROVEMENT` |
| Iterations completed | 8 |
| Wall hours | 0.39 |
| Baseline gen tok/s | 5.6 |
| Gate | ≥ 6.72 + needle PASS |
| Best gen tok/s | 5.5599417318106505 |
| Best candidate | 2 |
| Best knobs | BATCH=1024 UBATCH=512 |
| llama.cpp pin at start | 3057bb6 |
| Final service profile | `daily` (required) |

## Notes

See `.bench-logs/autoresearch.tsv` for per-iteration rows.
Baseline lock: [`autoresearch-baseline.md`](./autoresearch-baseline.md).
Loop invoke docs: [`autoresearch-loop.md`](./autoresearch-loop.md).

**No iteration hit the SUCCESS gate** (≥6.72 gen tok/s + needle PASS). Best needle-PASS gen was ~5.56 (`BATCH=1024 UBATCH=512`). Quantized KV (`q4_0` / `q5_0`) got higher raw gen in timings but **failed** needle retrieval. `FA=off` cannot load with quantized V cache. Partial `NGL` hurt decode. llama.cpp `b10947` rebuild ≈same as `b10931` / `3057bb66` and was rolled back.

Do **not** re-arm `/loop` until `./scripts/autoresearch-long-ram.sh reset` — budget already exhausted.

## A4 handoff (ninfer KV-pager cheap gate)

Autoresearch ended without ≥20% long-ram gen gain. Optional next step (one calendar day max):

- Scope: design notes + microbench of hot KV tiles in VRAM + warm in RAM for Qwen2 GQA — **not** GEMM vs llama.cpp.
- GO requires ≥1.5× vs frozen baseline (≥8.4 gen tok/s) on the same ~41k needle **and** needle PASS.
- Fail → write NO-GO addendum; park ninfer again; keep llama.cpp `long-ram`.
- Full ninfer runtime / replacing `llama-server` remains **unauthorized**.

Do not start A4 unless an operator explicitly schedules it after reading this result.

## A4 addendum (2026-09-13) — executed → **NO-GO**

Operator scheduled A4 after this `NO_IMPROVEMENT` result. Result: **NO-GO** (PCIe-bound). Tree parked: `~/app/ninfer-2070/docs/PARKED.md`.

**Do not** reopen long-ram autoresearch or the KV pager without new evidence. Capacity ops: [`long-context-ops.md`](../ops/long-context-ops.md). Speed path for coding: opt-in `daily-spec` ([`speculative-gates.md`](../ops/speculative-gates.md)).

| Field | Value |
|---|---|
| OUTCOME | `NO-GO` |
| Gate | ≥8.4 gen tok/s on ~41k needle **and** needle PASS |
| Evidence | `~/app/ninfer-2070/docs/kv-pager-spike.md` |
| Best KV-only proxy (hot=4k) | ~9.95 tok/s (H2D still ~1.06 GiB/step @ ~10.6 GiB/s) |
| Why fail | PCIe-warm traffic dominates; real MMVQ/FFN tax not included; needle PASS requires unauthorized full runtime; all-VRAM@41k is `long-gpu` territory (~26 tok/s already) |

**Park ninfer** again. Keep llama.cpp `long-ram`. Daily driver on `:8080` left on `CONTEXT_PROFILE=daily` after brief free/restore for the microbench.
