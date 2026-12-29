# Public 108 · Is a cached answer equivalent to rerunning the same repair?

[Issue #108](https://github.com/arathi-research/infer-engine/issues/108) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/aeeff24b9e187c1cd529af140b9eef51738599f3) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52433211234)

**Retain.** Six of 28 matched responses changed across two stock starts. Replacing A1 with A2 would lose three verified fixes. Keep sharing input context separate from caching whole answers.

## Matched repeats

Use the stock A1 and A2 starts from [public 89](public-89.md) with the same solo profile and seed 173. Bind short request digests to the repair roster and validate both panels against the sealed requests, rendered token sequences, and long-prefix seed protocol. Require the recorded short and long cache splits. Do not compare the modified kernel arms. These are deliberately repeated inputs, **not** an estimate of the production duplicate rate.

Read each pair in both directions. A1 → A2 means keep the first stock response in place of independently running the corresponding A2 request. Charge a loss for any task fixed by A2 but not A1, even if a different task would become correct. Responses are compared by fingerprint. A matching cache count is not proof of identical internal model state.

| Group | Pairs | Answer changed | Cached count changed | Primary changed | Holdout changed / scored | Verified changed |
| --- | --- | --- | --- | --- | --- | --- |
| short_original | 16 | 4 | 0 | 3 | 2/4 | 3 |
| short_transfer | 6 | 1 | 0 | 0 | not scored | 0 |
| warm_transfer | 6 | 1 | 0 | 0 | not scored | 0 |

The original workload had four independently scored pairs. Neither transfer condition had an independent verdict; absence is not agreement. No group achieved exact answer stability, including the two with unchanged aggregate solve counts.

## If the other response had been returned instead

| Group | Reuse | Input positions | Already cached | Fresh reads | Decode saved | Verified before → after | Lost | Gained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short_original | A1 → A2 | 6,204 | 0 | 6,204 | 3,980 | 9 → 12 | 0 | 3 |
| short_original | A2 → A1 | 6,204 | 0 | 6,204 | 3,898 | 12 → 9 | 3 | 0 |
| short_transfer | A1 → A2 | 3,125 | 0 | 3,125 | 1,779 | 3 → 3 | 0 | 0 |
| short_transfer | A2 → A1 | 3,125 | 0 | 3,125 | 1,771 | 3 → 3 | 0 | 0 |
| warm_transfer | A1 → A2 | 1,445,621 | 1,442,362 | 3,259 | 1,775 | 4 → 4 | 0 | 0 |
| warm_transfer | A2 → A1 | 1,445,621 | 1,442,362 | 3,259 | 1,733 | 4 → 4 | 0 | 0 |

These positions and decode tokens are the recipient-side work that would be skipped under perfect matching. They are **not** observed throughput improvements. For the six warm repeats, 1,442,362 positions were already cached; skipping them would avoid just 3,259 new input reads, not 1.45 million. Both prefix seeds are excluded from savings.

## Decision

Do not treat matching request parameters or a fixed seed as authorization to return a different run's completed text. Selecting A1 because it happened to solve more is hindsight; the reverse direction loses verified identities. This does not identify a cause of generation drift or rule out reuse of validated prefix state followed by an independent decode. It strengthens the case for evaluating future agent policies against both stock controls and independently scored repairs such as [public 105](public-105.md).

## Reproduction

Use [`deep256_reply_reuse.study(source)`](../../../research/qwen4/deep256_reply_reuse.py) on the same sealed public-89 directory as [public 107](public-107.md). Aggregate serialization is sorted two-space JSON with a final newline. The focused local checks passed (12 tests); portable CI also passed on the measured revision.

- Stock A1 SHA-256: `05032f585458684d53a9dccd47442ae6481c4a270f02fb410f45b1537bae5354`
- Stock A2 SHA-256: `0daedc5b3729f42fbe224c506b9b25f5e4354c4c455b08bfdd645d3dfd046711`
- Stock plan SHA-256: `9a541251aa9dfd366a98bb31933dcfc9934542d6e3ab2ac7bb8fd6fd06d4294d`
- Aggregate SHA-256: `9c7a12cd33cab35e55af6fa3348f2f8d581d91bf406f54ed63d618b60a7ff166`
