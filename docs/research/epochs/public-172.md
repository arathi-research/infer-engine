# Public 172 · Unrelated source growth did not grow the selected prompts

[Issue #172](https://github.com/arathi-research/infer-engine/issues/172) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/36031c160d05a30a1410c6d5d509983aed32f6b7) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52586505888)

**Retain.** At 128 policy files per project, the selected total stayed at 4,063 tokens versus 159,086 for full context. All 48 valid selections matched the declared dependencies. All 24 requests against damaged snapshots used complete context.

## Cold input across twelve repairs per variant

| Snapshot | Files each | Exact /12 | Full fallbacks | Full tokens | Selected tokens | Local tokens | Saved | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 8 | 12 | 0 | 10532 | 4063 | 3146 | 61.42% | True |
| permuted | 8 | 12 | 0 | 10532 | 4063 | 3146 | 61.42% | True |
| grown_4x | 32 | 12 | 0 | 39458 | 4063 | 3146 | 89.70% | True |
| grown_16x | 128 | 12 | 0 | 159086 | 4063 | 3146 | 97.45% | True |
| collision | 9 | – | 12 | 10862 | 10862 | 3146 | 0.00% | True |
| missing_transitive | 8 | – | 12 | 10418 | 10418 | 3146 | 0.00% | True |

Results sum **separate requests**, not one 159K prompt. The largest individual full prompt was 15,518 tokens. Local omits all policy files, including needed ones, so it is only a cost reference. The selector, original projects, oracle and serving tokenizer match [public 166](public-166.md). Task instructions were unchanged. No hidden grades or generations entered selection.

## What the stress test establishes

Reverse insertion order, then add unrelated policy groups with token-aware renaming of definitions and their references. The valid 4× and 16× variants each retain exactly the same chosen files for all twelve tasks, clearing the 25% threshold in both. At 16×, library cost was 93,007 full versus 2,463 selected and telemetry 66,079 versus 1,600. These are structured Python policy files, not arbitrary languages or dynamic imports.

In each project choose an actual transitive edge from public code, then separately duplicate a definition or remove the referenced assignment. Both conditions forced a full fallback on six requests per project, including tasks unrelated to that edge. No local shortcut. This conservative behavior loses all savings; it cannot recreate a definition that was deleted. An exact declared closure on valid snapshots still did not prevent the [silent miss](public-170.md) on the original project. No inference, throughput or quality claim for the grown repositories.

## Reproduction

Run [`deep256_slice_stress.study`](../../../research/qwen4/deep256_slice_stress.py) with the measured revision’s `research/qwen4` directory as the source. Use the frozen Qwen4 tokenizer; the growth and fault transformations are deterministic and require no worker. The focused local checks passed (23 tests); portable CI also passed on the measured revision.

- Public 166 aggregate SHA-256: `0506a0e4b0c29900b88605636fe808dc6db0429e2b28c53fd88b6fd3767553bf`
- Selector SHA-256: `4d477bc6dfe6ab851151e084ce5b3aec6582f66e10e134dbd05a500e67d94ea2`
- Tokenizer SHA-256: `f7e8a8cbfb234f5750dbfa25afd4dc19e3341533aef4446f60bb646bbd5bf92f`
- Fixture and oracle SHA-256: `74c2e26ee72eda5d37374ac7e0d28e69bba40bc041833640443e19c3597c6616`
- Aggregate SHA-256: `a666c0770e08502aa8fe38b7a12c83bff990d3019444f8db7afa9436e2476c14`
