# Public epoch 29 · MTP and prompt lookup stability

[Protocol and limits](https://github.com/arathi-research/infer-engine/issues/29) · [Earlier trigger drift](public-27.md) · [Harness](../../../research/qwen4/deep256_campaign_mtp.py)

## Result: blocked, keep stock

[Measured source](https://github.com/arathi-research/infer-engine/commit/bfce25b707db0041a34e6d1b5ea99c1ab919f929) · [reservation](https://github.com/arathi-research/infer-engine/issues/29#issuecomment-8104189417) · [handback](https://github.com/arathi-research/infer-engine/issues/29#issuecomment-8104317004)

All six fresh workers finished, but one host swap-in invalidated the bracket. No decision file, retry, timing qualification or deployment. The following counts are a read-only replay of the completed requests, not an accepted comparison. **Each start solved 14/22, but only 12 tasks passed on all six starts.** Removing drafting repeated all 22 answers, including eight failures.

| Recipe | Verified, first / second | Changed answers | Changed verdicts | Changed retry routes | Changed holdouts | Expert cache slots |
|---|---:|---:|---:|---:|---:|---:|
| S · stock | 14 / 14 | 5 | 2 | 2 | 1 | 9,400 |
| M · MTP only | 14 / 14 | 5 | 2 | 2 | 0 | 9,404 |
| N · no drafting | 14 / 14 | 0 | 0 | 0 | 0 | 9,944 |

- **M versus N:** five tasks changed answers only on M, none only on N (exact two-sided paired diagnostic 0.0625). Both N starts missed `batch-completeness`, which both M starts solved, and `assign_booths`, which M2 solved. Both N starts gained `picker-availability`. N fails the no-loss criterion. Its extra 540 expert slots and adjacent starts also prevent isolating the effect of MTP.
- **S versus M:** three changed answers unique to each pair, two shared (exact diagnostic 1.0). `launcher-options` and `picker-availability` flipped verdicts on stock; `launcher-options` and `assign_booths` flipped on M. Disabling lookup did not reduce the observed change count. Equal totals are not equivalent behavior.

The native logs and per-request counters agreed on all 144 requests, including six warm-ups and six exact tools. Every stock writer used both draft sources. Across both starts S accepted 9,096/9,590 drafts, including 7,964/8,245 from suffix lookup. M accepted 8,222/8,769 with no suffix offers. N offered none. Each panel contained 9,329 writer input tokens, zero reuse and zero reasoning tokens. Independent reconstruction matched the task hashes, paired counts, solve sets, draft exposure, clock arithmetic and grades recorded in the panels. The rejected timings are not a speed ranking.

## Why the window was rejected

One of 355 host intervals recorded a 4 KiB swap-in, no swap-out. The finer worker-side host samples bound the increment to 312.249–312.749 s after observation began, during S2, across the boundary between `assign_booths` and `shipment_route`. Both stock verdict changes had already been recorded more than 11 s earlier. The host counter does not identify a process. All 517 worker cgroup observations showed zero swap and no OOM. No hard pressure violation occurred; the original whole-window warning veto still applies.

Minimum free VRAM 1,959 MiB, minimum available RAM 40.67 GiB, maximum worker cgroup peak 26.14 GiB. All six workers drained. The original 256K profile, idle picker, API, router and monitoring were verified after restart. Charged 354.99 s including recovery, 873.36 s cumulative of 5,400 s. Previous ledgers unchanged.

**Next experiment:** keep the MTP head, lookup and expert cache capacity matched. Compare adaptive window costs with fixed costs alone on fresh stock controls. Verify effective placement and actual window choices before interpreting any change. Do not start with the bundled deterministic switch: it also changes CPU/GPU placement. Require repeatable verdicts and preservation of the reference solves before considering speed.

- Plan SHA-256 `c455ae23cdea41a7a87ef463510f3c5eae0c4397641f600b4197c6743d35dd35`.
- Engine SHA-256 `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3`; stock release `8dbf502e2a0931b3ce7547ca3b204266237802d1922bbe129859143d1f10d9e8`.
- Rejected-window receipt `c8b957584322b1cabb68a05eaed61e4c2049e218c8fcbc909174e7f05cb87f6b` (canonical digest of reservation, finish, paging summary and ordered per-worker evidence hashes). Raw requests, responses, logs and process receipts remain private.

## Design

Two fresh workers per recipe in one mirrored sequence: **S1 → M1 → N1 → N2 → M2 → S2**. S is stock Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4, 13 pool workers, automatic expert cache, Q4_0 MTP4, minimum p 0.5 with adaptive suffix lookup. M disables lookup only. N also removes the MTP head and its threshold. In particular, switching off the MTP head alone does not disable lookup. All recipes request a verifier ceiling of four; a stock lookup can extend a window. Verify each process's actual arguments, paired native summaries, emitted draft counts and suffix counters after drain.

Each process receives the same warm-up, then the same 16 original and six transfer jobs followed by one exact tool request. Cache and checkpoint flags off, seed 173, temperature zero, no thinking, no retries. Caps 32 / 768 / 192. Charge the wall time from the first writer through the tool, including primary and independent sandbox checks. Exclude warm-up, startup and teardown from panel time, but include them in the service charge.

Primary endpoint: count jobs whose answer digest changes between two M starts versus two N starts. Secondary: S versus M. A lead needs at least two fewer changed answers, no challenger answer or verified drift, and every solve from either reference preserved by both challengers. Exact paired probabilities use only discordant tasks and are descriptive. A repeated wrong answer is stable, not a correct solution. These are the same 22 tasks, not 132 independent observations. Two starts per mode, unequal spacing, automatic expert placement and shared templates limit attribution. This cannot qualify a deployment or prove reliability at long context.

## Execution

Use `run_deep256_campaign.py RUN --issue 29 --track mtp-stability --after-paging LEDGER_SHA256 --stability-parent REMAINDER_SHA256` on the frozen branch. This only seals a plan. The authorized owner can add `--execute` once against the unchanged inputs and existing reviewed campaign. The diagnostic has a separate, single-use continuation journal under the same lock, original boot, expiry and cumulative allowance. The previous journals stay read-only. Require 690 s available for work and reserve 180 s for recovery within the 900 s cap. Never displace an active client. Stop at an unsafe or incomplete observation; do not score a partial pair.
