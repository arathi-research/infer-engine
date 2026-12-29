# Public 135 · Cold escalation budget on twelve harder repairs

[Issue #135](https://github.com/arathi-research/infer-engine/issues/135) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/2e6fa1f18f9553b7a76d4b6d31913ad63e33ed8e) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52551941367)

**Retain.** Both domains keep at least 25% of eager first-only inputs in reserve through three extra calls. Each further call must be priced on its actual route and feedback payload.

## Cold prompt accounting

One six-task batch per domain. Use the installed Qwen template and tokenizer on the [unchanged harder tasks](public-130.md). Baseline: one eager full request per task, no feedback, 12,452 dispatch or 22,328 settlement input tokens. Start each candidate with six short calls costing 2,042 or 3,440 respectively. Disable cache and checkpoints; no public checks, hidden tests or expected solutions are embedded in the writer prompt. No model was run.

Each task has four states: short only, short plus a fresh full call, or both plus a full feedback call containing either the original broken function or the near miss in the same fence. The retry sees a public mismatch. Both fixed controls are charged even if a real writer would have passed. Combine choices using a dynamic program over tasks and number of extra calls. Each group covers 4⁶ = 4,096 assignments and 24 distinct rendered request positions. “Max” is the legal worst bill; “relaxed” can take a retry without first paying for that task's full call, so is an upper bound **only for these payloads**. “Saved” compares the legal worst bill to eager first-only. A negative value is an overrun.

| Extra calls | Ways per group | Dispatch max | Relaxed | Saved | Settlement max | Relaxed | Saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 2,042 | 2,042 | 83.6% | 3,440 | 3,440 | 84.6% |
| 1 | 6 | 4,209 | 4,475 | 66.2% | 7,374 | 7,828 | 67.0% |
| 2 | 27 | 6,642 | 6,849 | 46.7% | 11,762 | 11,922 | 47.3% |
| 3 | 80 | 8,770 | 9,118 | 29.6% | 15,504 | 15,902 | 30.6% |
| 4 | 195 | 11,144 | 11,352 | 10.5% | 19,598 | 19,858 | 12.2% |
| 5 | 366 | 13,219 | 13,569 | -6.2% | 23,281 | 23,811 | -4.3% |
| 6 | 581 | 15,488 | 15,736 | -24.4% | 27,261 | 27,745 | -22.1% |
| 7 | 732 | 17,528 | 17,885 | -40.8% | 30,924 | 31,677 | -38.5% |
| 8 | 780 | 19,761 | 20,013 | -58.7% | 34,880 | 35,419 | -56.2% |
| 9 | 640 | 21,801 | 22,088 | -75.1% | 38,541 | 39,102 | -72.6% |
| 10 | 432 | 24,018 | 24,128 | -92.9% | 42,494 | 42,765 | -90.3% |
| 11 | 192 | 26,021 | 26,167 | -109.0% | 46,139 | 46,426 | -106.6% |
| 12 | 64 | 28,170 | 28,170 | -126.2% | 50,071 | 50,071 | -124.3% |

## Decision

The ≥25% input saving holds through 3 and 3 extra calls respectively on these fixed controls. Both domains pass the through-three screen. This does not predict the number of real escalations, generated prior-answer lengths, grading time or solve rate. Measure the actual feedback payloads and compare both short policies against the deployed-style eager path with its own feedback; keep the first-only budget as a distinct reference. No service access, reservation or deployment.

## Reproduction

Run [`deep256_hard_budget.study`](../../../research/qwen4/deep256_hard_budget.py) on its own research directory with the pinned tokenizer, chat template and task set. No GPU or endpoint is required. The focused local checks passed (11 tests); portable CI also passed on the measured revision.

- Tokenizer SHA-256: `f7e8a8cbfb234f5750dbfa25afd4dc19e3341533aef4446f60bb646bbd5bf92f`
- Ordered task plan SHA-256: `d1f761398febd96e1fe7509c90fcf01b76d2e159863ac6d293a079d244a63887`
- Dispatch render SHA-256: `a0acef7fb3a83e9527a04c91898271cea8c4d76498d936bec70aa10c90c7a7ea`
- Settlement render SHA-256: `c5e80de85dfd41c51b85d1641368148c1ce7a16ffb04e5cdf7e2d29610aad8dc`
- Aggregate SHA-256: `ea783c29e59f3f88cf0122373096105df1bf1afe0170b77632f75091e5ebbcb3`
