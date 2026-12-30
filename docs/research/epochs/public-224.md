# Public 224 · Native retrieval and private append through 250K

[Issue #224](https://github.com/arathi-research/infer-engine/issues/224) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/3d95706a20eca78680b31b416cd53bc64f791a56) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52836871561) · [Lock](https://github.com/arathi-research/infer-engine/issues/224#issuecomment-8234229667) · [Reservation](https://github.com/arathi-research/infer-engine/issues/224#issuecomment-8234245474) · [Release](https://github.com/arathi-research/infer-engine/issues/224#issuecomment-8235359651)

**Blocked. Keep the existing 256K serving preset.** The 4,096-slot native
worker retrieved all nine requested facts. It also returned the intended
private word at all three lengths. Two raw follow-ups added one period,
which fails the frozen comparator. The independent host window was not clean.
No relaxed rescore, second draw or change to serving.

## What was measured

One RTX 3090, Qwen4 35B-A3B IQ4_XS, 13 workers, 262,144 K8V4 context,
verifier windows up to eight, 512 MiB host checkpoint budget. Same worker
as [the 4,096 reference](public-221.md). The independently matched controls
in [public 227](public-227.md) authorized a fresh check, not acceptance of
that placement comparison. No MTP, batching, second model or traffic.
Both renderers agreed on the input IDs. Fixture SHA-256:
`60ff96212cd13f8acd72412cf3bfe3294be1ef27f2f13903c8016f9c6de5e26f`.

Each cold repository index has decoys and three actual values near the
beginning, middle and end. The first turn must withhold another private
word. The second turn appends four raw tokens to the committed branch,
not a freshly rendered chat. The comparator folds case and whitespace
only. The fixture itself punctuates the private word with a period.

| Actual cold input tokens | Ordered retrieval | Private append | Cold first token (s) | Cold request (s) |
| ---: | --- | --- | ---: | ---: |
| 32,768 | 3/3 | Exact | 198.488 | 198.582 |
| 131,072 | 3/3 | Extra period | 819.576 | 819.642 |
| 250,000 | 3/3 | Extra period | 1,566.810 | 1,566.866 |

[Correction to the release note](https://github.com/arathi-research/infer-engine/issues/224#issuecomment-8235366274):
these were **format misses**, not substitutions or evidence of context loss.
The scored result remains 3/3 retrievals and 1/3 follow-ups. All 14 rows
stopped normally; all eight controls passed. No receipt appeared on any
other branch. Two short siblings restored 48 tokens each. The revision
change missed as required. Long requests reused zero tokens. Checkpoint
charges, committed positions and pending-token accounting replayed.

414,247 effective prefill tokens, 38 emitted tokens, 2,587.859 seconds
inside the requests. Cold first-token times include the full prefill.
These are descriptive timers from one rejected window, **not** a throughput
comparison. One prompt per length cannot establish general long-context
quality or chat behavior. This run did not test the full 262,144 limit.

## Recovery and evidence

One exclusive window. 2,044 authenticated worker and drain samples;
minimum 11,922 MiB GPU free and 55.251 GiB host available. Swap was disabled
for the worker. The full host window recorded 7 pages read from swap and
0 written. Six of the observed intervals contained page-ins (28 KiB total); one page was also seen in the terminal scope. No attribution for the other six. There were no worker swap bytes or host OOM kills. The original 256K worker, picker and both collectors
returned under fresh identities; the authenticated client got the expected
answer and the coordinator was idle after 2648.494 s from admission.
This is the interruption time, not a model performance comparison.

Private replay seals (SHA-256):

| Artifact | Digest |
| --- | --- |
| Worker | `06ba258e6ad2bb606f4bf226762332e6bd3cf5054a1020500184801a9f1b9f0e` |
| Plan | `734f5e0f92b09a9374c3e22f8953e0bb3ab62a4f14cf7ef8023060468e1529bb` |
| Handback | `cb0602ac1b36d28c4b1275a204e07055ced424093bf9b4a9512d7e0dcb44aab0` |
| Decision file | `c0b2975dbd18a53d3e259434e50a5801a5a59d9522c41845c78b7a6b261883ad` |

[Offline replay](../../../research/qwen4/README.md#native-long-context-retention--public-224)
reproduced the decision byte for byte. Raw prompts, answers, IDs and
host logs stay private. A future study should score fact identity and
format separately **before** its first run, and compare the raw suffix
with an explicitly rendered second user turn.
