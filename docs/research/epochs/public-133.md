# Public 133 · One independent public boundary per repair

[Issue #133](https://github.com/arathi-research/infer-engine/issues/133) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/0bd1e6e4f6b4b047814ce7058c2b07e23e04b306) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52550460578)

**Retain.** The extra public check caught 10 of 12 labelled near misses without rejecting a reference. It is worth measuring on actual generated repairs, not using as a replacement for independent grading.

## Public signal without private feedback

Freeze one extra case per [hard repair](public-130.md) from its written contract, without choosing examples from the near-miss implementations. Check the positional arguments are disjoint from both previous suites. In the unchanged isolation harness, run each check against the reference, the broken input function and the near miss. Require all gold passes and detection of at least three near misses in **each** domain. Do not select or edit a probe after scoring.

| Domain | Fixtures | Grades | Gold passed | Broken caught | Silent mutations caught |
| --- | --- | --- | --- | --- | --- |
| dispatch | 6 | 18 | 6 | 5 | 5 |
| settlement | 6 | 18 | 6 | 6 | 5 |

The original public checks caught all 12 broken answers but none of the 12 near misses. Combining those public checks with this extra boundary catches 22 of 24 labelled faulty programs; independent checks are still needed for the other two. One broken implementation would pass the extra boundary alone. This is a deliberately constructed mutation set, not a population accuracy estimate.

**Decision:** keep the probe outside prospective escalation and its billed verdict. Record its result separately on pristine short and full answers, then ask how often it flags a real public-pass/independent-fail answer or needlessly reroutes a verified one. No unseen repair result is imputed. No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

Run [`deep256_public_probes.study`](../../../research/qwen4/deep256_public_probes.py) in its own research directory with the original quality sandbox. The ordered manifest covers the additional inputs and expected result digests. The focused local checks passed (5 tests); portable CI also passed on the measured revision.

- Base ordered plan SHA-256: `d1f761398febd96e1fe7509c90fcf01b76d2e159863ac6d293a079d244a63887`
- Probe source SHA-256: `eccd0009e077f84bd14620073af715adea1ac7b16317260442b14fa8f83236b2`
- Probe plan SHA-256: `c0255e966cd70167f4ca71b2e5ee6b02d58014e1986863594cede5e97dd5f086`
- Aggregate SHA-256: `810d3536d362d39c006e2df4c22ef036900a4e79b3f8aaaaa921c200bfe4d229`
