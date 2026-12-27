# Public 68 · Bounding registers on the T6 copy

[Issue #68](https://github.com/arathi-research/infer-engine/issues/68) · **Retain stock.** The five-block launch bound recovered the intended CTA ceiling but caused stack traffic in the compute phase of **both** packed kernels. Reject the constrained implementation. No device launch or timing.

## Experiment

The [private overlay and inspector](../../../research/qwen4/deep256_bounds_study.py) checked the installed [packed path](public-59.md) and sealed [eight-lane copy](public-60.md), then built the full native MMVQ translation unit with the original SM86 recipe from Strata `3c7556d8b940b6547927767161afed78926ca7e6`. Qwen4 35B-A3B IQ4_XS, 256K solo, K8V4, MTP4, RTX 3090. Only the T6 sibling used `__launch_bounds__(256, 5)`. All 24 packed PTX entries retained the 256-thread bound; exactly the three T6 specializations received the five-block minimum. Only 8 and 32 lanes per row occur at the observed Q8_0 widths. Disassembly of stock before and after the private build was byte-identical.

| Code path | Registers/thread | Static instructions, 8 lanes | Static instructions, 32 lanes | Stack bytes/thread | Local load/store sites per kernel |
|---|---:|---:|---:|---:|---:|
| Installed | 45 | 784 | 800 | 0 | 0 / 0 |
| Eight-lane copy | 54 | 752 | 768 | 0 | 0 / 0 |
| Bounded copy | 48 | 752 | 784 | 8 | 1 / 2 |

Before the CTA barrier, the two cooperative images had identical memory site counts. Against stock, scalar quant load sites fell from 40 to 5; the five half-scale loads remained. Ten shared word stores replaced ten 128-bit and five word stores. The body retained 168 signed DP4As in 42 four-op chains, 42 contracted adds, 18 or 30 XOR shuffles and six output stores. The new `LDL.LU` and two `STL` sites were **after** the barrier. A shorter static listing than stock does not imply less executed work.

| K | Stock → cooperative → bounded CTA ceiling per SM | Modeled sectors/CTA, stock → bounded | Modeled bank rounds, stock → bounded |
|---:|---:|---:|---:|
| 512 | 5 → 4 → 5 | 864 → 216–228 | 51 → 48 |
| 2048 | 5 → 4 → 5 | 3,456 → 864–912 | 204 → 192 |
| 4096 | 3 → 3 → 3 | 6,912 → 1,728–1,824 | 408 → 384 |

The byte model checked unique ownership, guards, scales and the quant plane. Independent counts agreed for all eight alignment phases and for vectorized stock shared stores. These are modeled staging requests and architectural ceilings, **not** measured occupancy, DRAM traffic or latency. The K=4096 case remains shared-memory limited. A future candidate would need to shorten actual live ranges, not simply force a lower register allocation.

No new serving quality or throughput result. The picker, sealed configuration and serving generation were unchanged. [Procedure](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Rejected source build | `69a719ee6f22ac2f0975ef4a8cf16118ed5a3fff2bae5d2287c935ec0701052f` |
| Stock image, both inspections | `487e08c6c5dc86ad539a362bfffe6de216ad4f18dbaa5c2daaa589a5c56406ca` |
| Bounded image | `e644b9f130cade2b52a30a79e4fa36c49f862b6998c61df8123a0a55a4a67162` |
| Sealed build and decision | `c007c13e46220a7585338b53f70b6c28e7f420a0845488767aa235d63ae03ca6` |
