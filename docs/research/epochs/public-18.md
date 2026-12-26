# Public epoch 18 · Composition and confirmation decision

## Reviewed continuation

[Scope](https://github.com/arathi-research/infer-engine/issues/18#issuecomment-8103417962) · [paging review](https://github.com/arathi-research/infer-engine/pull/21). Reconcile all seven sources against the original stop and the separate follow-on ledger. Replace an offline-only source only with its own reserved, verified attempt. Recompute complete serving scores and bind partial receipts without scoring them. Rebuild the 22 writers, independent checks, tool inputs and 14 confirmation prompts. Check all 21 pairs; neither a microbenchmark nor isolation alone can establish a coding improvement. This is a read-only decision, not a launch or a new time allowance.

**Decision: keep stock.** [Frozen reducer](https://github.com/arathi-research/infer-engine/commit/fa8e2140f600e85b8b4b959a829a279076cd67f4). No single qualified for confirmation. None of the 21 distinct pairs has two non-regressing, comparable end-to-end results. Eleven pairs cross serving profiles and 18 use different coding panels; those sets overlap. There is no measured pair, combined speed estimate, live long-context confirmation or deployment.

| Single | Reviewed PR and head | Evidence SHA-256 | Decision |
|---|---|---|---|
| [AVX](public-3.md) | [#11](https://github.com/arathi-research/infer-engine/pull/11) · `70685485f044d9966ac869395a85000eff98b369` | `015be3425755aa43328491dc4f0b73f36ddd335bc1d2db8fafc32ef63d6f7cc9` | Negative microbenchmark, not a serving result |
| [CUDA](public-4.md) | [#12](https://github.com/arathi-research/infer-engine/pull/12) · `c526e2d2e8a2667c09b66ea815d9442537cdc101` | `f97a4cbb4d6c534a32705adf8e812496da1affa5b0dcddcbbc21bbe9317891c3` | Original stop preserved; no usable timing |
| [Failure-only reasoning](public-5.md) | [#22](https://github.com/arathi-research/infer-engine/pull/22) · `82cb2479927b945403a4bc82ce152aed9ac4f95a` | `c9f21c71962159b3df1af7f8b9919235f76134669b6be1fa2282afc82ce8a3e5` | 6/9 vs 1/9 retries solved in the first contrast; second control incomplete |
| [Private history](public-6.md) | [#23](https://github.com/arathi-research/infer-engine/pull/23) · `e5415852978f2eff80ae5864d4670c6c071d46ee` | `9c7c0f37e3a05c8e1fc62d58cde70f0cb08e87c2d5d15f00d03ffc27f0fd3cee` | Unpinned control missed a private marker before the intervention |
| [CPU grading overlap](public-7.md) | [#24](https://github.com/arathi-research/infer-engine/pull/24) · `79182b21676eb9d4ea04865d8ac768581fcd0e98` | `f724352c63f143f4f5a430e11f64be0999b225927c66b8532ebdbbec8c8fa368` | Replayed 12 vs 13 verified, 0.957× faster serial rate (95% interval 0.854–1.068); controls drifted |
| [Two slots](public-8.md) | [#25](https://github.com/arathi-research/infer-engine/pull/25) · `9eb7edf84d90d52d49df22722497c67e5d81ba9b` | `8d9a7ecb519b5337757dc4c2833219a1b2f59ad0992892bb36754f9f5a58c7fb` | No simultaneous busy-ID observation; the later sampling fix is not a measured result |
| [Four slots](public-9.md) | [#17](https://github.com/arathi-research/infer-engine/pull/17) · `b6cf2ff65065f6b9a9a7c0d4f361f61b9d3b6c77` | `3ac2fa8ba9ebb2155783db8b75a2cd7af9a08bdc0dad96652950a1ba1662d730` | Offline only: 499 s minimum exceeds the 420 s work allowance |

The four new windows used 448.03 s including recovery. All 450 host samples recorded zero page-ins from swap and zero page-outs to swap. With the original 70.34 s stop, the ledger charged 518.37 of 5,400 s. The reducer charged zero. Both ledgers and all review files stayed byte-identical. Verified the stock 256K generation after the final handback.

The three rejected brackets bind the partial arm evidence, not answers scored as failures or previous offline placeholders. The completed CPU comparison reproduced its sealed decision. The workload, grading controls and all 14 distinct confirmation inputs matched the original screen exactly, including the spare token counts below. These are counts, not retrieval results. In serial comparisons the full panel wall includes admission and receipt overhead once; it must cover the measured cases and tool.

Verification: 295 portable tests, 379 host tests, two five-test operator checks and the offline profiler check passed. The reducer rejects stale sources, tampered partial evidence, incomplete handoffs, missing costs and mismatched charges. Final offline receipt SHA-256: `405d61df6dc5cd602b2ec963c6fb8f2db33c6800095b08ae8cffc916f5cb969c`.

## Original offline screen

**Blocked, offline evidence only.** [Issue #18](https://github.com/arathi-research/infer-engine/issues/18) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/20faa3d16ac46ffe25f3d55d59f08333a1a1fadb). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

No end-to-end single completed, so **0 of 21 pairs are eligible**, including exploratory pairs. Eleven cross different serving profiles. The other ten pair solo interventions, but none has two non-regressing coding results. The only timed change regressed; the CUDA guard rejected the other native comparison. This is not a finding that either a wider worker or a reasoning policy is slower. There is no verified coding-rate ranking, quality lead or net speed estimate. Keep stock.

## Evidence matrix

| Single | PR | Reviewed head | Private evidence SHA-256 | Exclusion |
|---|---|---|---|---|
| [avx-prefetch](public-3.md) | [#11](https://github.com/arathi-research/infer-engine/pull/11) | [`70685485f044d9966ac869395a85000eff98b369`](https://github.com/arathi-research/infer-engine/commit/70685485f044d9966ac869395a85000eff98b369) | `015be3425755aa43328491dc4f0b73f36ddd335bc1d2db8fafc32ef63d6f7cc9` | negative microbenchmark |
| [cuda-down](public-4.md) | [#12](https://github.com/arathi-research/infer-engine/pull/12) | [`c526e2d2e8a2667c09b66ea815d9442537cdc101`](https://github.com/arathi-research/infer-engine/commit/c526e2d2e8a2667c09b66ea815d9442537cdc101) | `f97a4cbb4d6c534a32705adf8e812496da1affa5b0dcddcbbc21bbe9317891c3` | unsafe window |
| [effort](public-5.md) | [#13](https://github.com/arathi-research/infer-engine/pull/13) | [`f69c19c714536328b27a3a18e3fef3b22272b2bf`](https://github.com/arathi-research/infer-engine/commit/f69c19c714536328b27a3a18e3fef3b22272b2bf) | `30b0ad8156c3ebc76a4fdc37de6a6b68a65a4dd8244917b50117d497dcc800e6` | offline only |
| [mixed-prefix](public-6.md) | [#14](https://github.com/arathi-research/infer-engine/pull/14) | [`db918bc6d943bf0c4ef818808f2340bb65fa5620`](https://github.com/arathi-research/infer-engine/commit/db918bc6d943bf0c4ef818808f2340bb65fa5620) | `ef7e5461292417da898136bb4b0dd07b4aee65add834a1123779df9b21f7569e` | offline only |
| [cpu-overlap](public-7.md) | [#15](https://github.com/arathi-research/infer-engine/pull/15) | [`0252742daf15d9e5b5957ae5facebfc23b9bdac6`](https://github.com/arathi-research/infer-engine/commit/0252742daf15d9e5b5957ae5facebfc23b9bdac6) | `1a3f27f1a56b01579001b70cc4e9e9cfe1a568e5ad22d50d321fe619b816f542` | offline only |
| [duo](public-8.md) | [#16](https://github.com/arathi-research/infer-engine/pull/16) | [`da727fdd2eec17bae19f3a5ca92da0755b01c21d`](https://github.com/arathi-research/infer-engine/commit/da727fdd2eec17bae19f3a5ca92da0755b01c21d) | `5b3b95176749443ae753c7c906b55213ba2ae22863bad172efde4dfcd64228dd` | offline only |
| [quad](public-9.md) | [#17](https://github.com/arathi-research/infer-engine/pull/17) | [`b6cf2ff65065f6b9a9a7c0d4f361f61b9d3b6c77`](https://github.com/arathi-research/infer-engine/commit/b6cf2ff65065f6b9a9a7c0d4f361f61b9d3b6c77) | `3ac2fa8ba9ebb2155783db8b75a2cd7af9a08bdc0dad96652950a1ba1662d730` | exceeds work cap |

The CPU digest binds its completed decision. The CUDA digest binds reservation, terminal finish and the paging summary, not an accepted timing file. The other five digests bind the offline receipts. All seven used the same 22 writers, two available policy-tool wordings and tokenizer manifest. These are frozen inputs: the prefix isolation diagnostic did not run repairs and the two native experiments did not run a serving bracket. Both native plans bind the same binary and 26 independent grading controls. Overlap uses six drained blocks; two- and four-slot requests use different profiles and 12 pairs or six quartets. The two widths cannot be compounded. A future paired comparison must measure the candidate against both stronger-single flanks and, for net benefit, both stock flanks. A three-arm incremental result alone is insufficient.

## Confirmation decision

**No eligible candidate; no fresh confirmation.** The offline tokenizer rendered independent archives with keys at 5%, 50% and 95% of depth for each prospective slot. Fourteen distinct prompts and fourteen distinct expected-answer hashes fit their slot budgets. Completion allowance was 128 tokens in every case.

| Profile | Half prompt | Near-full prompt | Minimum spare after cap |
|---|---:|---:|---:|
| Solo | 131,112 | 260,040 | 1,976 |
| Duo | 65,576 | 128,040 | 2,904 |
| Quad | 65,576 | 128,039–128,040 | 2,904 |

Token counts do not prove retrieval, memory fit or concurrent occupancy. No live pair, long-context confirmation or soak ran. The only service interruption was the 70.34 s CUDA window. The stock return was verified, the ledger remained byte-identical across offline reduction, and no budget was transferred or reopened.

## Verification

267 portable tests and 28 targeted host, ledger and composition tests passed. Checked incompatible profiles, missing sources, reused evidence, tampered chains, missing costs, lost solves, an incremental win with net loss, shared retrieval keys and refusal of a live combined request. Private offline receipt SHA-256: `781998580f8fe9d1bbf5c5b27c11bc0e2ef3c7dfabc5440d93d1cb5f667c10ff`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
