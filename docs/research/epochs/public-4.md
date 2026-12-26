# Public epoch 4 · SM86 grouped Q4_K down projection

**Blocked: no admissible speed result.** Full grouped inference on synthetic fixtures matched byte for byte. The phase-2 transient reached its output checkpoint but a strict host counter check rejected the run during drain. Stock Qwen4 256K was restored. [Issue #4](https://github.com/arathi-research/infer-engine/issues/4) · [measured source](https://github.com/arathi-research/infer-engine/commit/0b6cd7e5e270da4965655612a45b068dee1b7800).

## What was measured

The installed engine relink matched the stock executable. All 120 tensor ranges (40 layers, 256 experts, eight active, 23/12, 2048×512) matched the GGUF header. The two alternate dispatches were identified from actual CUDA graph nodes, not inferred from the environment. The SM86 archive member supplied both SASS and emitted PTX. The first offline build used an unsupported cuobjdump flag, corrected before the window. Disassembler warnings did not name either measured section.

| Static resources or instruction sites | Per-entry | Grouped |
|---|---:|---:|
| Registers/thread | 39 | 64 |
| Shared bytes | 0 | 2,880 |
| Stack bytes | 0 | 16 |
| Global load sites | 11 | 69 |
| Local load/store sites | 0/0 | 3/7 |
| DP4A sites, SASS and PTX | 8 | 88 |
| Branch sites | 6 | 88 |

These are static sites, not executed instruction or spill counts. The T2/T3/T4 mix nominally reads 5,308,416 versus 1,769,472 down-weight bytes at 589,824 bytes per expert. Reuse competes with register and local-memory costs. The matched 3090 probe measured 840.21 GB/s device read+write, 19.39/18.82 GB/s H2D/D2H and 69.76 TFLOP/s BF16. At an earlier 99.45% cache hit fraction the 512-token device floor is 3.70 ms. Down-stage share is unknown, so there is no end-to-end speed estimate.

Two fresh full-phase processes changed only `STRATA_KQ_SPLIT` (absent → 1). Both passed counts 0–8, empty input, padded groups, shuffled destinations, finite values and unchanged guards. Both emitted the same 435,200 output bytes with three launches per fixture. The switch can also affect types 8 and 13, gate/up and matrix-vector paths. This is not a switch-level serving result.

The planned down-only screen used fixed split, layout 0, one phase-1 scratch state per fixture, old/grouped/old, 32 warmups and 12 triplets × 128 launches per arm for the mix and T1–8. **Zero admissible timing triplets.** The rejected frame was not sealed before the terminal counter check. No medians, intervals, solve changes or throughput conclusions. Three bounded units and release margin reserved 250 of 360 work seconds; a coding bracket plus checker reserve could not fit and was excluded in advance.

## Stop and recovery

The strict per-probe check requires unchanged host swap-in, swap-out and OOM counters through release. Host page-ins increased by **two 4 KiB pages** between clean drain samples 7 and 8 after the phase-2 cgroup was already gone. This is not evidence that the kernel or model swapped. There were no page-outs, worker swap events or OOMs. The continuous host policy recorded one warning and no violation in 71 observations (maximum gap 1.002 s); the stricter device check still ended the GPU queue. No retry or budget reset.

All three transients had 1 GiB RAM and zero swap limits, attributable processes and ten clean release samples. Sampled minima during probes: 23,849 MiB free VRAM and 58,427 MiB available RAM. Largest sampled cgroup usage was under 77 MiB. The window charged 70.34 of 540 s including recovery. The picker and engine returned on fresh invocations on the same boot. Both deployment checks and the idle authenticated stock API passed. Replaying the ledger refused further reservations; the unused 5,329.66 s is not reusable in this campaign.

Portable checks: 224 passed; targeted host, CUDA and window tests: 23 passed. Private evidence digests: full-phase receipt `5e3c035bceea1c7af9a4495db8cb477ab576540b496a19cc589a312b01941f35`; reservation, finish and paging records `f97a4cbb4d6c534a32705adf8e812496da1affa5b0dcddcbbc21bbe9317891c3`. No deployment.
