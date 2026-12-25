# Native checkpoint and replay roadmap · RTX 3090

Historical issue, PR and commit records referenced below remain private.

[Source baseline v0.1.0](https://github.com/arathi-research/infer-engine/releases/tag/v0.1.0) · Research queue #27 · First diagnostic #31 · [Epoch 28 blocker](epochs/28.md)

**Decision to make first:** does saving and immediately restoring the same prefix change a defined model value? If not, do not replace the restore implementation on this evidence. Six warm lookups got faster with explicit pinning, but the second private branch hit 64 tokens and stopped on length. No answer was retained. Treat stale state, different prefill grouping and ordinary control variation as distinct hypotheses.

The [isolated worker](../../research/qwen4/README.md#native-replay--epoch-31) is a diagnostic, not a picker preset. It patches a private export of the [pinned research source](https://github.com/arathi-research/Strata/tree/fcb3e827746e5fafd93d7e6e99b90a1c5a849432) and links the instrumented units against pinned stock archives. The sealed adaptive Strata binary remains the serving reference. A matching source revision is not proof of identical execution. Treat observations as **build-local** unless the uninstrumented build agrees with the serving reference on this fixture. Keep upstream MIT notices on derived code.

## 1. Native C++ checkpoint boundary

Start with a standalone adapter, not a second server. Keep model loading, quantization, prefill and verification in Strata. Own the comparison and checkpoint lifetime in `research/qwen4/`; keep any engine instrumentation in a pinned Strata research revision. Use the existing [snapshot contract](https://github.com/arathi-research/Strata/blob/fcb3e827746e5fafd93d7e6e99b90a1c5a849432/engine/include/strata/core/conversation_snapshot.hpp) for the first round trip.

- Bind each image to one owner namespace, model and draft identities, session geometry, KV layout, rendering and exact prefix IDs. Validate the full image and size limits before touching the destination. Equal token IDs do not authorize reuse of overwritten KV bytes.
- Capture only after producer completion. Join pending checkpoint and parked copies before reading or releasing host storage. Restore into a separate compatible session or a reset destination with invalid contents, never on top of the original live state without an overwrite check. Fence dependent streams before comparison. On failure discard the destination, never serve it.
- Inventory **defined** logical state: valid K/V cells and scales, pooled index keys and partial tail, block positions and masks, GDN recurrence and convolution history, PLE history, draft ring and cursor, and logical next position. Compare logical page order, not device pointers, uninitialized padding or unused future cells. Check guards separately.
- Offline gate: a CPU fixture must identify a single altered byte, wrong generation, wrong layer carve, truncated image and mismatched layout, reject cross-owner lookup, and ignore differences solely in invalid padding. Include a dirty-destination case so a skipped restore cannot pass. Block GPU work until these controls pass.

## 2. CUDA replay and first divergence

The first bracket isolates immediate restore. Regenerate the synthetic branch-B request using the [epoch 28 screen](../../research/qwen4/deep256_prefix.py) and bind the frozen render, token sequence and boundary before execution. Verify the 20,017-token prefix really is shared; do not infer a split solely from an API cache count. Use all 20,050 input tokens, including the identical 33-token suffix.

| Order | Fresh worker | Purpose |
| --- | --- | --- |
| C1 | Uninterrupted prefill | Cold reference |
| S1 | Split at 20,017, capture, continue without restore | Isolate segmentation and capture |
| R | Same split and capture, restore immediately, continue | Only arm that consumes the saved image |
| S2 | Repeat S1 | Check segmented control drift |
| C2 | Repeat C1 | Check cold control drift |

Use the registered recipe and stop rules (issue #31). No inserted A request, timing comparison or tuning. At the split compare R with its own synchronized pre-save image and both S controls. Compare all arms at the end of the suffix and the first common verifier window. Instrument only valid buffers: prove whether the active path materializes logits; otherwise compare the actual head reduction inputs and selected IDs. Compare proposed tokens before attributing a verifier difference. Stop token-by-token comparison once histories differ. Capture private evidence before a finish or grading check can discard it.

| Observation | Decision |
| --- | --- |
| Either pair of controls disagrees | Block cross-arm attribution. Preserve any direct round-trip mismatch separately. |
| R differs from its own capture | Localize the first failed component, layer, position and byte. Repair only that boundary in a new epoch. |
| R matches both S arms but S differs from C | Inspect prefill chunking, reduction order and capture effects, not cache capacity. |
| State agrees; verifier input or head differs | Trace the first differing producer using the [epoch 24 split](epochs/24.md). Do not assume the same cause. |
| All agree through finish | Immediate restore passed this fixture only. Next issue: insert private A before restoring B, then resume A and change the repository. |

### What the worker observes

- The split is after 20,017 trunk cells. MTP must have written the same number of cells using the actual next token as lookahead. R checks a fresh readback after poisoning and restoring the same device allocations. Only an equal readback can use the capture as its post-restore representative for cross-worker comparison. A direct mismatch ends the experiment before the suffix.
- The final prompt token is verifier row **20,049**, not the end of batched prefill. The suffix digest covers that row's final residual, **not** every cell in the cache. Position **20,050** starts the first generated window. Its anchor is the first emitted token; the remaining input IDs are proposals. Uncommitted proposals aren't answers.
- Never substitute recomputed logits for an unobserved head. Missing rows, unsupported layouts or an ambiguous reduction block attribution. Matching hashes do not establish parity for later turns, different prompts or sibling history.

One bracket only. A length finish is evidence, not a pass. No widening the cap or replaying until clean. Keep full IDs, prompts, logits and traces private. Record aggregate mismatch counts, first divergence, missing observations, safety minima and recovery. No GPU booking until separate authorization; follow the [epoch workflow](../../research/README.md#one-issue-and-one-pr-per-epoch).

## 3. RAM and VRAM placement · after state and history parity

Budget against **24 GiB VRAM and 64 GiB RAM**, not a target utilization percentage. First account for live weights, resident experts, KV, draft, graph workspaces, checkpoint images, transient copies and reserved headroom. Measure capture/restore bytes, PCIe transfer time, evictions, available RAM, minimum free VRAM and paging. Include the peak while old and new copies coexist. Retain the serving safety floors and reject over-budget images before allocation.

Compare the existing path to a bounded host image first. Only if transfers dominate, test a small device-resident hot set in a separate epoch; never evict live expert or KV state merely to raise utilization. Admit only complete immutable images, pin them while readers are active and reclaim only after the last completion fence. On pressure, drop optional unreferenced images and use cold prefill. Recheck parity on eviction, failed transfer and cancellation before measuring uninstrumented end-to-end benefit.

## 4. Agent-aware scheduling · after isolated placement wins

Keep one immutable prefix per authorized workspace and repository revision. Give each branch its own writable tail and recurrent, draft, sampling and cancellation state. A changed render, model, permissions or revision must miss. Exercise A → B → resume A, changed repository, reordered arrivals, cancellation and a long job competing with short jobs. Enforce bounded waiting; no cross-user hits or silent context truncation.

Compare equal work at 1 × 256K, 2 × 128K and 4 × 128K in **separate** guarded windows. Compare each preset to its own stock controls; never use the solo guard to admit a multi-slot run. Count all queue, retry and validation time. Primary outcome: independently verified coding tasks per elapsed hour. Also report per-agent p95 wait and first-token latency, solve rate, retries, peak memory and paging. Freeze workload, repetitions, acceptable drift and paired uncertainty limits before each measured epoch. Synthetic TTFT alone cannot qualify a change.

## Work split and release boundary

CPU work can proceed in parallel: one owner for C++ image validation, one for replay observation and corruption cases, one for private evidence grading. Agree on component names, valid extents and logical positions before integrating. One GPU owner serializes all device work. Keep `:8090` and the sealed deployment unchanged outside explicitly approved windows. A passing diagnostic permits the next experiment only; a production change still requires matched adaptive qualification and a separate deployment review. Deployment is separately managed and is not included in this repository.
