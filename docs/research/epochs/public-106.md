# Public 106 · How many full-context revisions fit?

[Issue #106](https://github.com/arathi-research/infer-engine/issues/106) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/cab4f8a5f4aa899c8d15e9ee48a707ac81cbf92a) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52432276042)

**Retain.** A short first answer plus a full revision with feedback can afford three escalations out of six on each panel. Worst-case input savings are 29.1% and 26.5% versus full first attempts alone. A fourth escalation breaks the 25% guarantee.

## Input accounting, not an outcome forecast

Reuse the [public 105](public-105.md) plan and exact source digests. Render 72 request variants with the installed Qwen tokenizer and chat template, six per task: short and full first attempts, then short and full revisions for each of two fixed submissions. Check room for a 768-token response on every call within 262,144 tokens. No answer is generated and no prefix hits are credited.

The eager route starts with the whole repository and revises in full context. All three alternatives start short. A sends a fresh full request without feedback, B revises in full context with its own prior submission and the public mismatch reason, C revises with the same feedback but no repository. The fixed payloads are the broken and near-miss implementations. They bound the **specified controls only**: arbitrary model replies may have a different size. In particular, near misses passed the primary grader; these are payloads for counting, not observed retry triggers. No case, expected output or gold answer is prompted.

### Largest cold input bill in tokens across six tasks

| Panel | Route | 0 failed | 1 failed | 2 failed | 3 failed | 4 failed | 5 failed | 6 failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fulfillment | Eager retry | 19,963 | 23,727 | 27,441 | 31,001 | 34,543 | 38,038 | 41,514 |
| fulfillment | A · fresh full | 3,109 | 6,526 | 9,903 | 13,223 | 16,531 | 19,807 | 23,072 |
| fulfillment | B · feedback full | 3,109 | 6,873 | 10,587 | 14,147 | 17,689 | 21,184 | 24,660 |
| fulfillment | C · feedback short | 3,109 | 4,064 | 4,969 | 5,720 | 6,453 | 7,139 | 7,806 |
| metering | Eager retry | 9,537 | 11,386 | 13,158 | 14,921 | 16,634 | 18,304 | 19,947 |
| metering | A · fresh full | 1,623 | 3,273 | 4,885 | 6,489 | 8,064 | 9,625 | 11,160 |
| metering | B · feedback full | 1,623 | 3,472 | 5,244 | 7,007 | 8,720 | 10,390 | 12,033 |
| metering | C · feedback short | 1,623 | 2,153 | 2,606 | 3,050 | 3,444 | 3,795 | 4,119 |

### Primary B · lower bound on savings across the same failed tasks

| Panel | Escalations | Scenarios | Min saving vs full first | Min saving vs eager retry |
| --- | --- | --- | --- | --- |
| fulfillment | 0 | 1 | 84.4% | 84.4% |
| fulfillment | 1 | 12 | 65.6% | 71.0% |
| fulfillment | 2 | 60 | 47.0% | 61.4% |
| fulfillment | 3 | 160 | 29.1% | 54.4% |
| fulfillment | 4 | 240 | 11.4% | 48.8% |
| fulfillment | 5 | 192 | -6.1% | 44.3% |
| fulfillment | 6 | 64 | -23.5% | 40.6% |
| metering | 0 | 1 | 83.0% | 83.0% |
| metering | 1 | 12 | 63.6% | 69.5% |
| metering | 2 | 60 | 45.0% | 60.1% |
| metering | 3 | 160 | 26.5% | 53.0% |
| metering | 4 | 240 | 8.6% | 47.6% |
| metering | 5 | 192 | -8.9% | 43.2% |
| metering | 6 | 64 | -26.2% | 39.7% |

Per domain and policy the enumeration covers 729 settings: each of six tasks independently contributes no retry or one of two payloads. Compare each setting with eager first writers alone for the strict screen. The second comparator charges eager revisions on the same subset with the same payload choices. Compute the minimum ratio saving per setting, not a ratio of unrelated maxima.

## Decision

B clears the required three-task threshold in both domains. If every task escalated it could cost 23.5–26.2% more than full first attempts alone, even though a matched eager-retry bill would be higher still. Keep all observed failures in the eventual comparison; three is a cost boundary, **not** permission to discard hard tasks. A live test still needs the actual prompt and output counts, independently verified identities and elapsed time through grading against both eager starts.

## Reproduction

From the pinned research directory run [`deep256_revision_budget.study(Path.cwd())`](../../../research/qwen4/deep256_revision_budget.py) with the Qwen fixtures. The result uses sorted two-space JSON with a final newline. The focused local checks passed (15 tests); portable CI also passed on the measured revision.

- Control plan SHA-256: `3249b70129d66fcc1a0a10b83d6639be3a347fac7dc62675a37ae8e1048cb3e9`
- Fulfillment source SHA-256: `a3e477576aae072b657d1b31b671fe6e0ab12d36083bcce11c4211d69cea3773`
- Metering source SHA-256: `df3f13b4400f2da3c2284724c245d8a8b49ac0bc58eda457478ee91e37b9475d`
- Tokenizer fixture SHA-256: `f7e8a8cbfb234f5750dbfa25afd4dc19e3341533aef4446f60bb646bbd5bf92f`
- Fulfillment renders SHA-256: `57c81546b1263e52e0e1dbd9a3b7b7be8bcd5fd6debd0d9c4100b9ddcc67b7b5`
- Metering renders SHA-256: `e597090d2906e5f2373fd97c68a96fcfb4085949a7bb6acbef8446aebfcc5cf1`
- Aggregate SHA-256: `e26b29a08a88e0af9b23da6f3930d94a78163707fca05a8d9183235b60098934`
