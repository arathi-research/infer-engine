# Public epoch 29 · MTP and prompt lookup stability

[Protocol and limits](https://github.com/arathi-research/infer-engine/issues/29) · [Earlier trigger drift](public-27.md) · [Harness](../../../research/qwen4/deep256_campaign_mtp.py)

## Design

Two fresh workers per recipe in one mirrored sequence: **S1 → M1 → N1 → N2 → M2 → S2**. S is stock Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4, 13 pool workers, automatic expert cache, Q4_0 MTP4, minimum p 0.5 with adaptive suffix lookup. M disables lookup only. N also removes the MTP head and its threshold. In particular, switching off the MTP head alone does not disable lookup. All recipes request a verifier ceiling of four; a stock lookup can extend a window. Verify each process's actual arguments, paired native summaries, emitted draft counts and suffix counters after drain.

Each process receives the same warm-up, then the same 16 original and six transfer jobs followed by one exact tool request. Cache and checkpoint flags off, seed 173, temperature zero, no thinking, no retries. Caps 32 / 768 / 192. Charge the wall time from the first writer through the tool, including primary and independent sandbox checks. Exclude warm-up, startup and teardown from panel time, but include them in the service charge.

Primary endpoint: count jobs whose answer digest changes between two M starts versus two N starts. Secondary: S versus M. A lead needs at least two fewer changed answers, no challenger answer or verified drift, and every solve from either reference preserved by both challengers. Exact paired probabilities use only discordant tasks and are descriptive. A repeated wrong answer is stable, not a correct solution. These are the same 22 tasks, not 132 independent observations. Two starts per mode, unequal spacing, automatic expert placement and shared templates limit attribution. This cannot qualify a deployment or prove reliability at long context.

## Execution

Use `run_deep256_campaign.py RUN --issue 29 --track mtp-stability --after-paging LEDGER_SHA256 --stability-parent REMAINDER_SHA256` on the frozen branch. This only seals a plan. The authorized owner can add `--execute` once against the unchanged inputs and existing reviewed campaign. The diagnostic has a separate, single-use continuation journal under the same lock, original boot, expiry and cumulative allowance. The previous journals stay read-only. Require 690 s available for work and reserve 180 s for recovery within the 900 s cap. Never displace an active client. Stop at an unsafe or incomplete observation; do not score a partial pair.
