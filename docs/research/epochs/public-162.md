# Public 162 · Select dependencies before the first call

[Issue #162](https://github.com/arathi-research/infer-engine/issues/162) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/46af2a0cee6c69259adf4d7874744249cdb11b78) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52577495210)

**Retain.** All three source probes retained the declared dependencies with 78.9% fewer UTF-8 bytes. Freeze this selector before the new projects. This is not a token, solve or latency result.

## Public source comparison

| Probe | Seed | Declared dependency |
| --- | --- | --- |
| Free name | `compare` body | `first_difference` |
| Instruction | Name `first_difference` | `first_difference` |
| Transitive | Name `compare` | `compare` and `first_difference` |

Whole source snippets from `deep256_split`, `deep256_repeat` and `deep256_bounds` form small virtual file inventories, not a scan of every file in the engine. Charge the complete bytes of every included file on every probe. The selector retained **1,410 of 6,681** snapshot bytes, saving 5,271. All required names were covered and the saving clears 25%. The denominator excludes task text, wrappers, retries and output.

## Boundary of the result

Resolve explicit top-level names and follow their dependencies, preserving source order. No referenced policy means no project context. Ambiguity, unsupported input or an unresolved or cyclic dependency calls for the full snapshot, never a partial guess. These controls do not establish support for arbitrary Python repositories. The two new projects must separately test whether the retained files are sufficient and whether the serving template still saves input. No model load, new answers, or changes to serving.

## Reproduction

Run [`deep256_context_closure.study`](../../../research/qwen4/deep256_context_closure.py) on the `research/qwen4` directory at the measured revision. The three public dependency lists are separate from selection. The focused local checks passed (6 tests); portable CI also passed on the measured revision.

- Aggregate SHA-256: `eee77c8082b21f68b1e1aad6a65b71ab3c898ee04ac406314f7b804b714b079a`
