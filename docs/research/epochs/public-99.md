# Public 99 · Warm 240K siblings versus direct repairs

[Issue #99](https://github.com/arathi-research/infer-engine/issues/99) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/2ad0fcc04ca33769180bad699201436fde13e732) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52428619365)

**Retain.** The 240K context added one verified fix in each stock control (4/6 versus 3/6), but cost 72–74 s to seed. It would take 285–1,350 six-task batches to break even at the recorded rates. Do not warm it just for a small batch.

## Six matched repairs per stock start

Pair each [public 89](public-89.md) transfer repair with the same task after a single cold seed. All responses stopped normally. Every long sibling reused at least 240,387 native positions, above the 220,000 floor. No short verified identity was lost. Two response fingerprints changed in A1 and three in A2; even between stock starts one short and one long fingerprint changed. This is not a deterministic answer cache.

| Control | Short fixes | Warm fixes | Short batch, s | Seed + overhead, s | Warm batch, s | Break-even batches |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 3 | 4 | 6.112 | 72.030 | 8.096 | 1350 |
| A2 | 3 | 4 | 6.388 | 73.571 | 8.259 | 285 |

| Control | Input | Median first token, s | Median reply, s | Median verdict, s | Fresh reads | Reused | Verified/h at four batches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | short | 0.222 | 0.852 | 0.978 | 3125 | 0 | 1767.0 |
| A1 | warm | 0.348 | 1.195 | 1.327 | 3259 | 1442362 | 551.7 |
| A2 | short | 0.225 | 0.865 | 0.995 | 3125 | 0 | 1690.7 |
| A2 | warm | 0.349 | 1.247 | 1.366 | 3259 | 1442362 | 540.3 |

## Decision rule

Short cost charges all unassigned short-panel time after removing the other tasks and the tool. Long setup charges the actual seed reply (71.969 / 73.525 s) and the residual (0.061 / 0.045 s). The six through-verdict intervals then recur. At one batch the long path took 80.126 / 81.830 s. All four-batch rates and break-even counts are projections, not repeated measurements.

For *n* batches, compare `n × warm fixes / (setup + n × warm cost)` with `short fixes / short cost`. Neither arm reaches the required 10% advantage by four batches. Even with setup free, the rates imply only 0.66% / 3.13% upside. Near parity makes the crossover especially sensitive to jitter. This does not argue against a long request when the extra context itself is needed.

## Reproduction

Run [`deep256_warm_value.py`](../../../research/qwen4/deep256_warm_value.py) via `study(source)` on the frozen private inputs. The result is a sorted, two-space-indented UTF-8 JSON object with a final newline. The focused local checks passed (17 tests); portable CI also passed on the measured revision.

- direct_A1: `05032f585458684d53a9dccd47442ae6481c4a270f02fb410f45b1537bae5354`
- direct_A2: `0daedc5b3729f42fbe224c506b9b25f5e4354c4c455b08bfdd645d3dfd046711`
- direct_plan: `9a541251aa9dfd366a98bb31933dcfc9934542d6e3ab2ac7bb8fd6fd06d4294d`
- Aggregate SHA-256: `085015a5be4233598bd432a13b8b9855999fdd990797c6c6d3762f4b9a84f3fa`
