# Public epoch 35 · Offline decision replay

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/35) · [Reader](../../../research/qwen4/run_deep256_decision_replay.py) · [Draft decisions](../../../research/qwen4/deep256_replay_drafts.py) · [Route decisions](../../../research/qwen4/deep256_replay_routes.py)

## Result · retain stock, use replay before another live trial

The [offline engine](https://github.com/arathi-research/infer-engine/commit/aaa99792d3cd836c73668b7aa729c4ff7d9b9274) reconciled **132 writer requests, 36,043 verification rows and 11,533,760 routed entries** with no mismatches. These are repeated jobs across six measured arms, not 132 different tasks. All five reports were byte-identical on a second replay. No new generation, timing result or deployment.

### Observed work

| Archive | Arm | Verified / 22 | Verification rows | Nonresident entries | Offloaded |
|---|---|---:|---:|---:|---:|
| Draft costs | A1 | 14 | 6,036 | 8,240 | 0 |
| Draft costs | B1 | 13 | 6,096 | 7,889 | 0 |
| Draft costs | B2 | 11 | 6,177 | 7,953 | 0 |
| Draft costs | A2 | 14 | 6,000 | 8,355 | 0 |
| Placement | A1 | 14 | 5,843 | 7,589 | 0 |
| Placement | B1 | 15 | 5,891 | 7,817 | 0 |

**Drafts.** The two diagnostic arms recorded 198 and 193 writer rounds. All six writers agreed on the first two choices and acceptance counts: 30 accepted of 33 offered across those twelve common rounds. The next choice differed on every writer. Adaptive costs chose four width-6 and two width-12 lookups; fixed costs chose six width-4 MTP windows. Only two final answer digests matched. Comparison stops at that first split; replay cannot say what a different choice would have generated.

**Placement.** B1 logged a 0.15 share but no nonresident GPU reads. The archive has request counters, not a layer dump. It cannot distinguish small miss groups from staging or eligibility constraints. The extra verified solve is not evidence that PCIe offload worked. Both original trials remain rejected.

### Synthetic assignments, not historical GPU reads

| Share | Fixed: groups / entries | Minimum-one: groups / entries |
|---|---:|---:|
| 0 | 0 / 0 | 0 / 0 |
| 0.15 (38/256) | 644 / 644 | 672 / 925 |
| 1 | 4,702 / 5,208 | 4,702 / 5,208 |

All 291 combinations of miss count and share agreed with the pinned C++ count rule and the dispatcher's minimum-one condition. At 0.15 the alternative selected 28 additional groups serving 281 entries **in this fixture**. One expert can serve many rows; counting only distinct experts misses that difference. No estimate for B1 follows from this distribution.

**Next evidence needed:** one untimed, host-planned native capture with per-request boundaries, expected window counts and an independent file digest. Reconcile it against real writer counters before deciding whether minimum-one merits a live comparison. Do not combine with fixed draft costs.

## Evidence

Use the [read-only CLI](../../../research/qwen4/README.md#offline-decision-replay--public-epoch-35) with the input fingerprints in the original reports. Reports contain no code, answer text, paths or per-expert IDs. Private evidence and synthetic inputs remain outside the repository.

- Draft report SHA-256: `0046b291e04a21943e4115e8a491bf35aeffbe72d374db977b0099264443a82b`
- Placement report SHA-256: `53a2e2d59654fbd9e52cdfac51d0a9d5663c087e6336951cc554b8c8c89c51c5`
- Synthetic input SHA-256: `c4c1c301456d0b1e5b8dd05daa9f44b7ee204978e57764ffe0987a352d065b77`
- Synthetic 0.15 report SHA-256: `c20ccd56cb63977152c565a4a40482ce4158d674a97681c8f998858d1a993774`
- Offline manifest SHA-256: `b29432c2d028d59fd07a42c9da0868fa473a4e283e601d157b7498d9ffe7688c`

## Design

Can we check a scheduling or placement idea against saved work before spending another GPU window? Start with a CPU-only replay of recorded decisions, not a simulator of model logits. No model files, prompt text, service access, worker starts, profiling or GPU reservations. No command in the evidence is executed. Run both inputs twice and require identical aggregate reports.

Use the published plan, journal and rejected-window fingerprints from [draft scheduling](public-31.md) and [expert placement](public-32.md). Bind the plan to the journal and the per-arm files to the published evidence digest. Reject inconsistent receipts, missing or extra arms, changed settings, mixed generations and unfinished releases. Preserve the original rejection: neither timing bracket can support a performance conclusion.

- **Writers.** Reconcile each request with the original prompt, answer digest format, completion counts and grading receipts. Recount verified solves without re-executing generated code. For each of 22 writers per arm, check routed entries = (generated + offered − accepted) × 40 layers × 8 experts. This check is specific to the uncached, full-routing recipe. Exclude warm-up and tool calls from these totals.
- **Drafts.** Recompute schedule fingerprints, widths, source totals and emitted lengths from the six reduced writer traces on each side. Compare only through the first different choice, different acceptance or shorter trace. Equal accepted counts do not prove equal tokens. The delimiter and flush are not scored.
- **Placement.** Request totals can verify actual offloaded entries but cannot identify which distinct experts co-occurred. A separate route stream carries the layer, verification width, ordered distinct experts, row counts and residency. Its independently supplied digest and window count must match. Replay CPU-only, fixed share and minimum-one assignment on the same stream. A planned read assumes eligible layers and sufficient staging and pinning, not an observed transfer.

## Independent reference

Strata `3c7556d8b940b6547927767161afed78926ca7e6`, `engine/include/strata/core/expert_source.hpp:507`. The CPU reference called `PcieModel::pick` with learned balancing disabled and `(nmiss * numerator) >> 8` as the fixed count. Zero numerator bypasses the picker. The optional minimum-one rule was evaluated separately as at `engine/src/core/expert_source.cpp:5622`; no CUDA or serving code was launched. The checked grid is 97 counts × 3 fractions, not 291 model benchmarks.

The portable [synthetic sweep](../../../research/qwen4/test_deep256_decision_replay.py) covers zero through 96 distinct misses, then repeats a two-miss case where each expert serves twelve rows. To reproduce the 0.15 report from `research/qwen4`, use a new file in a private directory:

```sh
python3 -B - "$NEW_DUMP" <<'PY'
from pathlib import Path
import sys
from test_deep256_decision_replay import route_sweep
path = Path(sys.argv[1])
with path.open('x') as out:
    out.writelines(route_sweep())
path.chmod(0o400)
PY
python3 -B run_deep256_decision_replay.py routes "$NEW_DUMP" --windows 3 \
  --source synthetic --fraction 0.15 \
  --sha256 c4c1c301456d0b1e5b8dd05daa9f44b7ee204978e57764ffe0987a352d065b77
```
