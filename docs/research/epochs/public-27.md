# Public epoch 27 · Route retries by primary feedback

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/27) · [Frozen input fingerprint](https://github.com/arathi-research/infer-engine/issues/27#issuecomment-8103696747) · [Original reasoning experiment](public-5.md) · [Worker controls](public-7.md)

**Retain the current policy.** Using the first off control saved 413 of 3,530 retry tokens (11.7%) but lost `utf8-clipping`. The other off control also failed that repair. The rule changed its decision on three identical writer inputs across serial workers. No live trial, new service interruption or deployment.

## Policy replay

The original writer verified 13/22 tasks. Of nine primary failures, the rule chose six low and three off retries. The off choices were `utf8-clipping`, `batch-completeness` and `first-writer-latency`. The final control lacks a grade for the last of these. Counts below cover retries only, not the common first pass. Ranges are sensitivity bounds, not observed totals.

| Selection | Unknown | Output tokens incl. reasoning | Reasoning tokens | Verified recoveries | Sum through verdict, s |
|---|---:|---:|---:|---:|---:|
| Always low | 0 | 3,530 | 1,265 | 6 | 15.333 |
| Always off, A1 | 0 | 2,287 | 0 | 1 | 8.756 |
| Always off, A2 | 4 | 1,016–4,084 | 0 | 2–6 | — |
| Routed, A1 | 0 | 3,117 | 830 | 5 | 12.935 |
| Routed, A2 | 1 | 2,664–3,431 | 830 | 5–6 | — |

The three other missing A2 controls are transfer tasks; the rule uses their observed low rows. For the one missing selected off response the worst-case saving is only 99 tokens (2.8%). Even if that response solved its task, the verified set would still have lost `utf8-clipping`. The five paired off retries differed in two answer hashes, one verdict and five native count signatures. The original source reports a 768-token interruption; no completed retry was reconstructed from that log.

## Stability across workers

All three serial workers verified 13/22, but not the same 13. Only 19/22 decisions agreed, or 7/10 among tasks that failed on at least one worker. These are matched inputs, not three independent estimates of the routed policy.

| Task | Original serial | Serial A1 | Serial A2 | Overlap B, separate |
|---|---|---|---|---|
| `launcher-options` | Pass | Mismatch → low | Mismatch → low | Mismatch → low |
| `picker-availability` | Mismatch → low | Pass | Pass | Mismatch → low |
| `first-writer-latency` | Exception → off | Mismatch → low | Format → off | Exception → off |

Across the serial controls, nine answers changed hash, seven changed length, three changed primary result code, two changed primary and verified pass status, and one changed its independent verdict (`picker-availability`). Draft counts changed on all 22 tasks, including 13 with identical answer hashes. This does not isolate a cause. The overlap worker had three answers and lengths outside the serial observations and different draft counters on all 22, but no new task-level route or verified verdict outside that set. The earlier overlap bracket still lost one solve against its own controls.

## Question

Can we spend at least 10% fewer **generated retry tokens** than always using low reasoning, without losing any of its verified repairs? Choose once from the primary writer feedback: low for a semantic mismatch or neutral transfer feedback, off for other primary failures. Do not retry a successful primary check, even if an independent check failed. The rule cannot inspect the retry, task identity or private checker result.

## Design

This is a retrospective screen, not a new inference run. Reuse the frozen Qwen4 IQ4_XS solo 256K recipe, K8V4, Q4_0 MTP4, seed 173, temperature zero, 768 output tokens, no intentional reuse. Match the 16 original and six transfer jobs, holdouts, parent hashes and both rendered retry templates. Keep the low sweep fixed. Substitute off retries from the first and final control **separately**. Count reasoning in generated tokens; never combine the best responses from different controls.

The last control stopped during the sixth retry. An absent graded receipt is unknown, not a free attempt, a verified failure or a success. Show sensitivity bounds of 1–768 generated tokens and zero or one solve for each missing off row if completed. A low choice uses its actual low record even if the corresponding off row is absent. Sum per-retry service through verdict only for fully observed selections. These sums omit initial writers, the shared tool and other panel overhead. They are not elapsed panels, confidence intervals or rates.

Require both routes, all selected observations, at least 10% savings and no lost low solve under either substitution. Also require identical routing across the original writer set and both independently started serial controls. Compare the pipelined panel separately against the three serial values for each task. Changes in answer hashes, draft counts, failure categories and held-out verdicts need not change the route. No retrospective result authorizes a live change.

## Replay

Use `run_deep256_campaign.py RUN --issue 27 --track retry-route --source-digest SHA256` on the frozen epoch branch. In the new private run directory, seal `sources.json` with the reviewed composition's `issue`, `run` basename and `evidence` digest plus a `files` map of SHA-256s: `writer1` for the original effort journal and `A1`, `B`, `A2` for the grading panels. The external digest covers `[evidence, files]` in canonical JSON. A changed input, a reused destination or `--execute` is an error. Future invalid effort replies record bounded finish and token metadata before rejection; this does not change or complete the historical journal.

[Frozen source](https://github.com/arathi-research/infer-engine/commit/2a4356dfb2b5d6337be88c3b9b0a8e104ed971e4) · [reviewed source registry](public-18.md). Input fingerprint: `ce3b483656b9694316d08c0e721c7725d6d0728048fef4d2e493318341b1d79f`. Offline receipt SHA-256: `27f335c7cff511cc45160eff7d0325f0d0f79dfd094ad775eb4fc71a901027b6`.

Independent calculations reproduced the task selections, losses, cost and solve bounds, complete service sums and every control contrast. Passed 311 portable and 396 host tests, two five-case operator suites and the offline profiler check. Verified that the previous ledger and charges were unchanged and the same stock 256K serving generation and router were healthy. No fresh memory, throughput or long-context measurements.
