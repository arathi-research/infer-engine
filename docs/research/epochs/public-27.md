# Public epoch 27 · Route retries by primary feedback

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/27) · [Frozen input fingerprint](https://github.com/arathi-research/infer-engine/issues/27#issuecomment-8103696747) · [Original reasoning experiment](public-5.md) · [Worker controls](public-7.md)

## Question

Can we spend at least 10% fewer **generated retry tokens** than always using low reasoning, without losing any of its verified repairs? Choose once from the primary writer feedback: low for a semantic mismatch or neutral transfer feedback, off for other primary failures. Do not retry a successful primary check, even if an independent check failed. The rule cannot inspect the retry, task identity or private checker result.

## Design

This is a retrospective screen, not a new inference run. Reuse the frozen Qwen4 IQ4_XS solo 256K recipe, K8V4, Q4_0 MTP4, seed 173, temperature zero, 768 output tokens, no intentional reuse. Match the 16 original and six transfer jobs, holdouts, parent hashes and both rendered retry templates. Keep the low sweep fixed. Substitute off retries from the first and final control **separately**. Count reasoning in generated tokens; never combine the best responses from different controls.

The last control stopped during the sixth retry. An absent graded receipt is unknown, not a free attempt, a verified failure or a success. Show sensitivity bounds of 1–768 generated tokens and zero or one solve for each missing off row if completed. A low choice uses its actual low record even if the corresponding off row is absent. Sum per-retry service through verdict only for fully observed selections. These sums omit initial writers, the shared tool and other panel overhead. They are not elapsed panels, confidence intervals or rates.

Require both routes, all selected observations, at least 10% savings and no lost low solve under either substitution. Also require identical routing across the original writer set and both independently started serial controls. Compare the pipelined panel separately against the three serial values for each task. Changes in answer hashes, draft counts, failure categories and held-out verdicts need not change the route. No retrospective result authorizes a live change.

## Replay

Use `run_deep256_campaign.py RUN --issue 27 --track retry-route --source-digest SHA256` on the frozen epoch branch. In the new private run directory, seal `sources.json` with the reviewed composition's `issue`, `run` basename and `evidence` digest plus a `files` map of SHA-256s: `writer1` for the original effort journal and `A1`, `B`, `A2` for the grading panels. The external digest covers `[evidence, files]` in canonical JSON. A changed input, a reused destination or `--execute` is an error. Future invalid effort replies record bounded finish and token metadata before rejection; this does not change or complete the historical journal.
