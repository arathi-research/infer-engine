# Public 225 · Native chat through a private loopback API

[Issue #225](https://github.com/arathi-research/infer-engine/issues/225) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/d7c5a53eb31869cecf00b030ef024a9a09aa0817) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52845108515) · [Lock](https://github.com/arathi-research/infer-engine/issues/225#issuecomment-8235463942) · [Reservation](https://github.com/arathi-research/infer-engine/issues/225#issuecomment-8235475745) · [Release](https://github.com/arathi-research/infer-engine/issues/225#issuecomment-8235551979)

**Reference matched. Retain the current service.** One private native
process passed the short API panel. This removes one integration unknown,
not the [long-context hold](public-224.md). No customer traffic, public
listener, sealed file, preset, boot unit or model alias was changed.

## Live requests

The adapter owned an ephemeral IPv4 loopback listener and a disposable
bearer. It drove `infer-canary` through pipes, with an attested process
identity for cancellation. Same RTX 3090 and Qwen4 35B-A3B IQ4_XS as the
[4,096-slot project reference](public-213.md): 13 workers, K8V4, 262,144
context, greedy verifier, thinking off. No draft or prompt sharing. The
worker reset between submissions. Independent input rendering preceded
the grant. One 240-second worker limit inside a 600-second interruption
cap including 180 seconds reserved for recovery.

| Check | Observation |
| --- | --- |
| Credentials and model inventory | Both absent and invalid bearers returned 401; authenticated model listing matched. |
| Bad requests | Malformed JSON and both invalid token caps returned 400 before inference. |
| Text and limits | Nonstream and streamed replies agreed. One-token request emitted the correct prefix with `length`. |
| SSE and Unicode | Both complete streams had the expected IDs, fragments, usage and terminal. A multibyte character crossed token boundaries. |
| Cancellation | A second caller got 429 during prefill. The client disconnected; the worker acknowledged cancellation before emitting a token. The next reset answered correctly. |
| Tools | One declared function and its exact arguments parsed. An independent fixed tool-result turn gave the right answer. No tool ran. |
| Project regression | All 13 prompt and completion traces matched: 12 repairs and one independent reset. |

14/14 protocol cases, then 13 project turns; the additional overlapping
busy call was not a generation. The 21 submitted prompts totaled 14,706
tokens including the cancelled request. 988 emitted tokens. The panel
SHA-256 was `1eb1d6555c9919ed1833ae2aacf03d49f17f38f0bf9d866cd90fcbb4334d02d7`.

Only after the original service returned did the unchanged primary and
holdout checks run on the client-visible fixes. Both sets passed 11/12;
`telemetry/rollup_failures` failed both, exactly as before. The 24 decisions
matched the reference, not a perfect score. There was no selection or
second attempt. Offline replay reproduced the sealed result without
running submitted code again.

## Deployment boundary

The private worker exited and drained. Its listener closed. The sealed
picker scripts and boot unit still matched the installation; authenticated
status reported `qwen4-256k`, one 262,144-token slot and no switch error.
There was no public canary or change to undo.

The offline adapter check serialized the 32,768-, 131,072- and 250,000-token
cold prompts through both frame formats and matched **every input ID**.
Those were not live HTTP generations. The 300-second standalone default
would be shorter than the observed 128K and 250K cold prefill times. The
standalone operator can opt into a longer deadline, not a larger GPU grant.

One short window does not qualify sustained traffic, streamed tools,
reasoning, multi-client inference, MTP, shared state or long HTTP conversations.
No paired speed controls were run; time includes loading, cancellations,
client work and resets. Do not infer token throughput. Before a separate
release review, test rendered multi-turn retention and sustained client
compatibility with the intended deadlines and verify clean host counters.

## Recovery and evidence

One exclusive window. 76 authenticated worker and drain samples;
minimum 11,876 MiB GPU free and 55.406 GiB host available. Swap was disabled
for the worker. The full host window recorded 0 pages read from swap and
0 written. All 131 observer samples were free of paging warnings. The original 256K worker, picker and both collectors
returned under fresh identities; the authenticated client got the expected
answer and the coordinator was idle after 136.416 s from admission.
This is the interruption time, not a model performance comparison.

Private replay seals (SHA-256):

| Artifact | Digest |
| --- | --- |
| Worker | `d21dbb9a64faef65182530602e9c6022b601d4bae6bd893705998639229f5398` |
| Plan | `ebce81af91577350c2b3b72cf950acf31adf183c34dce83e6733f9aa8572b419` |
| Handback | `7e2badb779be48ea929be405a515e1ac6355fdf8f57b49760c1214a8f8de04e1` |
| Decision file | `5e77d861466579f62dc0b7619018353a28bb3789c622d33b8774aef24f44d4a0` |

[Run the adapter on a separate host](../../../README.md#local-native-api-canary) ·
[Replay the sealed result](../../../research/qwen4/README.md#private-api-canary--public-225).
Raw requests, outputs, bearer material and host evidence are not published.
