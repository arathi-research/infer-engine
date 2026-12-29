# Public 100 · A one-round draft brake

[Issue #100](https://github.com/arathi-research/infer-engine/issues/100) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/f79469d9085b664f1a96162b6bb2583040d1cd0b) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52429290544)

**Retain.** After a zero-accept round, capping the next proposal at two drafts put 17 and 20 accepted positions at risk. Only 0 and 6 rejections were avoidable. Keep the existing draft schedule.

## Matched diagnostic schedules

Use the [public 31](public-31.md) six-writer diagnostic schedules, not their timing. Each panel, journal and draft tape is pinned by digest. Verify all nine responses, including the final flush; only the six writers count. A nonempty proposal with zero accepts is the signal. On the very next round of that writer, retain the first two drafts plus the ordinary output. Widths of three or less are unchanged. Neither a single-output round nor the end of a writer carries a signal forward.

| Arm | Source | Offered | Accepted | Clipped rounds | Rejections saved | Accepts at risk |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | lookup | 638 | 619 | 5 | 0 | 15 |
| A0 | mtp | 206 | 173 | 2 | 0 | 2 |
| B0 | lookup | 377 | 361 | 3 | 5 | 16 |
| B0 | mtp | 451 | 412 | 5 | 1 | 4 |

## Is the signal better than chance?

| Arm | Rejections saved | Accepts at risk | Expected saved | Expected at risk |
| --- | --- | --- | --- | --- |
| A0 | 0.00% | 2.15% | 1.058 | 15.942 |
| B0 | 10.91% | 2.59% | 1.535 | 24.465 |

The random control samples the same number of eligible rounds within each writer and recorded width. Its values are exact expectations in positions, not expected fractions of whole requests. The adaptive control saved none of 52 rejections. The alternate control saved 6 of 55 and beat chance, but would discard 20 of 773 accepted positions. Require ≥10% of all rejections removable, ≤0.5% of all accepts at risk and a strictly better yield than chance in **both** arms. Neither passes.

The next window is often productive even after a miss. This is a fixed-schedule count, not a resimulation of generation. Removing a position changes subsequent proposals; the analysis cannot imply answer equivalence, latency or a safe runtime override.

## Reproduction

Run [`deep256_draft_brake.py`](../../../research/qwen4/deep256_draft_brake.py) via `study(source)` on the frozen private inputs. The result is a sorted, two-space-indented UTF-8 JSON object with a final newline. The focused local checks passed (10 tests); portable CI also passed on the measured revision.

- A0 schedule: `b119479717b269dca64dc2f3e0aa49676594bcabe793d9f934ec54b9e7270b72`
- B0 schedule: `802b18957a889e766305ec14634815557a04135a3517457668962ea50ead9834`
- Aggregate SHA-256: `9a4bd4e699cd52101f2f06400ea4f12c699c1fdffcd031053eed0bf35482b99c`
