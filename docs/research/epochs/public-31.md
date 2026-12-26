# Public epoch 31 · Fixed speculative window costs

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/31) · [Earlier draft comparison](public-29.md) · [Harness](../../../research/qwen4/deep256_campaign_policy.py)

## Design

Can fixed window costs improve verified repairs per hour without sacrificing any stock solve? Only B sets `STRATA_SPEC_FIXED=1`. This uses the built-in cost curve instead of learning window prices from round times. It does **not** freeze acceptance history, disable suffix lookup, disable prompt CPU sharing or force GPU placement. The bundled deterministic switch would change several of those at once.

One RTX 3090, Qwen4 35B-A3B IQ4_XS, Dec 7 MTP4, minimum p 0.5, K8V4, one 262,144-token slot and 13 pool workers. Four uninstrumented fresh starts A1 / B1 / B2 / A2. Each runs the warm-up, the same 16 original and six transfer jobs with four additional independent checks, and an exact tool. Greedy seed 173, 768 tokens per writer, no thinking, retry or prefix reuse. Include failures, grading and the tool in wall time. Compare both B starts to both controls. Each 95% interval resamples 22 matched tasks 10,000 times, charging fixed panel costs once and reselecting the faster control. The intervals describe these tasks, not variation across machines or long sessions.

After timing, separate A0 and B0 processes trace the first six writers. A tool header delimits the sample; an ungraded writer flushes the buffer. Compare executed widths and sources, not just draft acceptance. The trace writes themselves may influence adaptive costs. Do not equate instrumented schedules with measured ones. Raw token columns are discarded on success or failure.

## Admission and decision

On `epoch/31-draft-costs-live`, use `run_deep256_campaign.py` with `--issue 31 --track draft-costs`. The original reviewed ledger digest, remainder digest and last single-window journal digest bind `--after-paging`, `--stability-parent` and `--policy-parent` respectively. Freeze before `--execute`. Budget: 900 s including at least 180 s for recovery. Minimum pre-admission work allowance 670 s. Preserve earlier charges, identity, release evidence and expiry. No fresh budget or retries.

Both candidates must preserve all reference solves, share at least six original solves and reproduce answers and verdicts within each recipe. A speed lead needs identical outputs, at least 5% more verified work beyond control drift and paired lower limits above parity. A separate quality lead needs two extra solves and at least 85% of the faster rate. No greater than 3% unchanged-work regression. Require evidence of an actual schedule change before considering a combination. Neither short-panel evidence nor this research PR qualifies a deployment.
