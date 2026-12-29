# Public 166 · Context cost before the first answer

[Issue #166](https://github.com/arathi-research/infer-engine/issues/166) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/fde573a0d80a13ec47e0b4e5767ca9a518ff3f42) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52580496736)

**Retain.** The same twelve repair instructions cost 4,063 tokens with the selected source versus 10,532 with every file. Both projects still save over 25% even when two extra full calls are charged.

## Cold input tokens, not generation speed

| Project | Reference | Full | Selected | Local | Saved vs full | Covered |
| --- | --- | --- | --- | --- | --- | --- |
| library | local | 2114 | 652 | 652 | 69.2% | True |
| library | direct | 2084 | 806 | 622 | 61.3% | True |
| library | transitive | 2103 | 1005 | 641 | 52.2% | True |
| library | all | 6301 | 2463 | 1915 | 60.9% | True |
| telemetry | local | 1432 | 432 | 432 | 69.8% | True |
| telemetry | direct | 1408 | 543 | 408 | 61.4% | True |
| telemetry | transitive | 1391 | 625 | 391 | 55.1% | True |
| telemetry | all | 4231 | 1600 | 1231 | 62.2% | True |

Use the [public 162](public-162.md) source-only selector and [public 164](public-164.md) qualified fixtures with the actual Qwen4 rendering template. Compare two functions per reference type in each project. Keep the same task and broken definition. Count both role framing and policy text. The largest full input was 1,067 tokens, below the 262,144-token context after the 768-token answer allowance. All 12 selected contexts cover their declared dependencies. Four selected requests are already local; local-only for the other eight omits required information.

## Worst case for every subset size

| Additional full calls | Subsets each | Library maximum | Library saving | Telemetry maximum | Telemetry saving |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 2463 | 60.9% | 1600 | 62.2% |
| 1 | 6 | 3530 | 44.0% | 2332 | 44.9% |
| 2 | 15 | 4597 | 27.0% | 3059 | 27.7% |
| 3 | 20 | 5650 | 10.3% | 3759 | 11.2% |
| 4 | 15 | 6697 | -6.3% | 4456 | -5.3% |
| 5 | 6 | 7733 | -22.7% | 5150 | -21.7% |
| 6 | 1 | 8764 | -39.1% | 5831 | -37.8% |

Enumerate all 64 subsets per project. Charge the six selected first attempts plus one **additional pristine full** call per chosen function, taking the maximum bill at each subset size. In both projects three such calls can break the 25% target, and four can erase the entire advantage. These are sensitivity bounds, not a measured failure probability or a feedback retry with an earlier answer attached. Output tokens, actual accuracy, live resources and rates remain unmeasured here. No serving changes.

## Reproduction

Run [`deep256_project_costs.study`](../../../research/qwen4/deep256_project_costs.py) with the measured revision’s `research/qwen4` directory as the source. Use the pinned tokenizer and template, no worker or generation. The focused local checks passed (25 tests); portable CI also passed on the measured revision.

- Public 164 aggregate SHA-256: `9b9eb3d986f380be7d3c58ee1eacb1cbd1b58f63141ac48814c502c12827bb69`
- Tokenizer SHA-256: `f7e8a8cbfb234f5750dbfa25afd4dc19e3341533aef4446f60bb646bbd5bf92f`
- Request and render bindings SHA-256: `502dfd9ddcc9a687552a31384cca056b61824194d71e477b0032503e7edd021c`
- Fixture and oracle SHA-256: `74c2e26ee72eda5d37374ac7e0d28e69bba40bc041833640443e19c3597c6616`
- Aggregate SHA-256: `0506a0e4b0c29900b88605636fe808dc6db0429e2b28c53fd88b6fd3767553bf`
