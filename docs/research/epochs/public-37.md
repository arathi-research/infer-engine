# Public 37 · Native layer routes on the coding panel

[Protocol #37](https://github.com/arathi-research/infer-engine/issues/37) · [Decision replay](public-35.md) · [Earlier placement window](public-32.md)

## Question

The earlier host-planned worker logged no PCIe offloads despite 7,817
nonresident writer entries. Distinct misses must coincide in **one layer
of one verification window** for the integer selector to choose anything.
Does rounding leave enough work for a minimum-one assignment to matter?
The earlier run has no layer dump, so this is a fresh observation, not a
reconstruction of those 7,817 entries.

## Fixed method

One untimed, private Qwen4 35B-A3B IQ4_XS worker, one 262,144-token slot,
K8V4, adaptive MTP4, 13 pool workers, automatic expert cache. Keep the
stock binary and arguments. Only disable device-only hit planning and
enable the private native route dump. Do not force the observed PCIe share.
Use seed 173, the same warm-up, 16 original and six transfer writers, four
independent transfer checks and one exact terminal tool call. No reuse,
thinking, retries, extra delimiter prompt or second worker.

Bind the seven startup cycles to the native startup log. Bound every
request with observed file lengths and the native output and draft counts.
Require ordered, complete 40-layer cycles, eight routes per verifier row,
no skipped tails, and agreement with independent per-writer native hit and
miss counters. Exclude the startup cycles, warm-up and tool; only an
unscored terminal tool suffix may remain in the native stdio buffer.
Seal the private dump on worker release. Run the [offline reader](../../../research/qwen4/README.md)
only after verified handback. Reconcile the sum of per-writer replays with
an independent pass over the exact contiguous writer byte range.

Compare CPU-only, integer share `floor(misses × 38 / 256)` and minimum-one
at the same fixed 0.15 share on identical routes. Minimum-one assigns the
last eligible group when there are two through six misses. Count the rows
using that expert, not just one distinct group. The replay assumes every
layer is eligible and no helpers or peers; actual offloads are separate.

**Screen:** consider a separate live trial only if the extra assignments
cover at least 5% of all nonresident writer entries **and** touch at least
six writers. This does not predict speed, quality or transfer cost.

## Reading the native layout

The first decoder rejected the seventh startup width before computing any
placement result. [Format finding](https://github.com/arathi-research/infer-engine/issues/37#issuecomment-8107211134):
`verify.cpp` splits a wide solo window into two groups. Each 12-row window
has two consecutive six-row dispatches per layer. `expert_source.cpp` makes
a separate rounding decision for each. Count one logical window for the
draft receipt but two decisions per layer; do not merge expert sets.
`generate.cpp` also reads the first 27 tokens of the 28-token warm prompt
through the verifier (12, 12, 3). The last token starts its width-one decode.
Require all of these widths in order, not a search for the first plausible
writer boundary. Only the offline decoder changed; the capture and screen
are unchanged.

## Limits

One idle-only window, 480 seconds including a 180-second recovery reserve.
Keep the existing boot, expiry, 5,400-second total and all prior charges.
Use the existing private router, ownership, paging, resource and drain
checks. A paging warning rejects the live window even if the sealed data
can support a descriptive offline count. No deployment or GPU retry.
