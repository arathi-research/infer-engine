# Public 164 · Twelve cross-file repair controls

[Issue #164](https://github.com/arathi-research/infer-engine/issues/164) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/8f6c41835194a40da2919070e8da7718645a78d5) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52579214363)

**Retain.** After correcting a sandbox-incompatible fixture, all twelve references passed both suites. Public checks rejected every broken version but accepted every near miss. Independent checks caught all twelve near misses.

## Final qualification

Two original eight-file policy snapshots, six functions each. Two tasks per project need no policy, two refer to one definition, and two require a second file to resolve a referenced constant. The selector from [public 162](public-162.md) sees the public instructions, broken function and available files, not the declared solution, grade or expected file list. The separate oracle derives the required files from the assignments and checks the declared ordering and closure.

| Project | Reference | Public cases | Independent cases | Gold passed both | Broken rejected publicly | False accepts public | False accepts combined | Files selected | Exact / 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| library | local | 8 | 6 | 2 | 2 | 2 | 0 | 0 | 2 |
| library | direct | 8 | 6 | 2 | 2 | 2 | 0 | 2 | 2 |
| library | transitive | 9 | 6 | 2 | 2 | 2 | 0 | 4 | 2 |
| telemetry | local | 8 | 6 | 2 | 2 | 2 | 0 | 0 | 2 |
| telemetry | direct | 8 | 6 | 2 | 2 | 2 | 0 | 2 | 2 |
| telemetry | transitive | 8 | 6 | 2 | 2 | 2 | 0 | 4 | 2 |

Each panel has three labeled implementations per task and two isolated checks per implementation. Across the 72 final grades, 49 public and 36 independent distinct case inputs were used. All 12 contexts exactly matched the oracle without a single fallback, missing or surplus file. Combined false accepts fell from 12 of 24 deliberately incorrect versions to zero. This targeted set demonstrates detection, **not** a model error rate or proof of arbitrary correctness. No worker start or routing change.

## Correction before any model use

The [first revision](https://github.com/arathi-research/infer-engine/commit/1918bcaff45515bb9c504d8254c95d8fafe516bf) failed qualification ([CI](https://github.com/arathi-research/infer-engine/actions/runs/52578778450)): 11/12 gold passed both, and one near miss failed publicly instead of reaching the independent check. The checkout versions used `set.add`, outside the frozen sandbox’s permitted method set. All three versions now use dictionary membership and assignment. Test inputs, expected outputs, policy constants, checker, hidden tests and the frozen selector stayed fixed. The original failed aggregate is retained separately. No answers from a model informed the change.

## Reproduction

Run [`deep256_project_controls.study`](../../../research/qwen4/deep256_project_controls.py) with the measured revision’s `research/qwen4` directory as the source. Use the isolated checker for both suites; no inference is involved. The focused local checks passed (21 tests); portable CI also passed on the measured revision.

- First failed aggregate SHA-256: `09948c80dccca765c5fabb893447ddd8852825e0c3499d589aaa7ee9730b3c85`
- Fixture and oracle SHA-256: `74c2e26ee72eda5d37374ac7e0d28e69bba40bc041833640443e19c3597c6616`
- Selector source SHA-256: `4d477bc6dfe6ab851151e084ce5b3aec6582f66e10e134dbd05a500e67d94ea2`
- Library source SHA-256: `f428ca9f9b7df4c2fb7fc57ba4b0458feb09b9fc4a45d8d845dfa6b40e55aa1d`
- Telemetry source SHA-256: `72009ca5d1e699b03dde0875365dfebcc13949522feb3a474f1b3c5da77245ed`
- Checker source SHA-256: `0d017e7ec2c837c4f7c858439a467e6ebb0aea2390a9886b3e989ba0dbf553be`
- Aggregate SHA-256: `9b9eb3d986f380be7d3c58ee1eacb1cbd1b58f63141ac48814c502c12827bb69`
