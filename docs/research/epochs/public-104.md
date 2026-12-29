# Public 104 · What native cache counters say about long requests

[Issue #104](https://github.com/arathi-research/infer-engine/issues/104) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/e48b2cac62724b2f0d97b9deb923f9043c2ffc07) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52431362679)

**Blocked.** No request in the seven-day snapshot reached 240,000 tokens. The warm-versus-cold comparison is unobservable, not a zero hit rate. Keep current cache behavior.

## Coverage before interpretation

Take one query-only snapshot of all normalized request rows started in the seven days before registration (end excluded). Project five fields only; sort without deduplicating. No requests were made. Rows describe the observer feed, not necessarily every request served, a particular client, or independent tasks.

| Scope | Total | Stop | Tool | Limit | Cancelled | Error | No finish | Bad finish | Any missing | Any invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Window | 887 | 884 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 0 |
| Long | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Finish categories partition rows. The last two columns are flags, not additional outcomes. Three finishes were missing; there were no other missing fields. A stop is a transport finish, not a verified solution.

| Scope | Reconciled | Sum mismatch | Invalid type | Missing |
| --- | --- | --- | --- | --- |
| Window | 887 | 0 | 0 | 0 |
| Long | 0 | 0 | 0 | 0 |

All recorded counts obey `prompt_read + reused == prompt_total`. For coverage only, bin those totals after capture. This does **not** substitute a shorter workload for the registered test.

| Total prompt tokens | Rows |
| --- | --- |
| 0–8,191 | 51 |
| 8,192–32,767 | 159 |
| 32,768–131,071 | 409 |
| 131,072–239,999 | 268 |
| 240,000–262,144 | 0 |
| Above 262,144 | 0 |

## Unmet comparison

| In band | All rows | Prompt reads | Median reads | Timed normal | Median normal reads | Median engine TTFT, s |
| --- | --- | --- | --- | --- | --- | --- |
| cold | 0 | 0 | n/a | 0 | n/a | n/a |
| partial | 0 | 0 | n/a | 0 | n/a | n/a |
| warm | 0 | 0 | n/a | 0 | n/a | n/a |

Only in the target band, cold means zero reused, warm means at least 220,000 reused and partial is the remainder with reconciled counters. Reads would include failed turns; engine latency would use only timed stops and tool completions. Neither the six-normal-turn minimum per extreme nor the denominators for 80% warm coverage and 2× separation exist. Do not equate time to first engine token with client latency or infer prefix identity from counters. The [controlled long-context comparison](public-99.md) remains separate evidence. A subsequent field study should register a populated band before looking at its latencies.

## Reproduction

Use [`deep256_field_reuse.freeze(database, destination)`](../../../research/qwen4/deep256_field_reuse.py) once and run `study(destination)` against that private snapshot. For the descriptive histogram count `rows[*][0]` in the inclusive ranges above. Capture time, request identifiers and ordering are not report inputs. The focused local checks passed (5 tests); portable CI also passed on the measured revision.

- Normalized projection SHA-256: `c498be686ad34ff43bbfb6f96a2328649ca9bbbd8f6030bb4d0f26f67ce78427`
- Aggregate SHA-256: `34819ee4b6e63cf865d0c24ab6e576f2ad6980c17beb2874c9bab37f2e426b78`
