# Public 163 · All five model inputs were cached

[Issue #163](https://github.com/arathi-research/infer-engine/issues/163) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/386ca7f18ed7ef7a4b85a5b6737dfd597da9a6e2) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52578111553)

**Retain.** Both read-only sweeps found all 30.522 GiB of logical weight data resident. No pages entered or left the cache between observations. Loading more weights is not the same as making the worker faster.

## File residency, not worker RSS

| Role | Bytes | Resident bytes, first | Resident bytes, second | Tail bytes | Resident both (pages) |
| --- | --- | --- | --- | --- | --- |
| native | 19922402432 | 19922402432 | 19922402432 | 3200 | 4863868 |
| ple | 11520258240 | 11520258240 | 11520258240 | 192 | 2812564 |
| packed_dense | 809652736 | 809652736 | 809652736 | 512 | 197670 |
| draft_dense | 67713024 | 67713024 | 67713024 | 2048 | 16532 |
| draft_experts | 452984832 | 452984832 | 452984832 | 0 | 110592 |

The 8,001,226 observed 4,096-byte pages were resident in both sweeps. Per file: zero stable nonresident, gained and lost pages. Count only the actual final bytes of each partial page. Each role exceeds the registered 95% threshold in both sweeps. The files are distinct by device and inode. PLE refers to the shard actually named by the configuration, not every file with a similar name.

## Observation bounds

The owner was eligible for Linux `mincore` on each artifact. Both passes used `PROT_NONE` private mappings and the observer's `read_bytes` delta was **0 bytes** per pass. No payload reads, advice, fault-in or eviction. Before and after: the same frozen file stamps, stock process, router and serving generation. The two snapshots are close in time and not atomic across the files. A page may turn over between samples, and the next cold start need not find the same state.

This does not show worker charge, pinned RAM or which pages the kernel could reclaim. Do not add these cached bytes to the available-memory estimate in [public 161](public-161.md). A separate page-locked arena can still create memory pressure. No inference requests, deployment or speed claim.

## Reproduction

On the original Linux host with the attested stock worker, call [`deep256_file_residency.study`](../../../research/qwen4/deep256_file_residency.py) in a dedicated observer on the [public 138](public-138.md) private directory. The old stop pins the file set; the residency observations are new. The focused local checks passed (8 tests); portable CI also passed on the measured revision.

- Public 138 plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Public 138 journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Public 138 evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Aggregate SHA-256: `4d3878589504c20ba24631f4a1dd2d2061557ed681e443fc8a9685562305db31`
