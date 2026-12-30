# Public 199 · Compare native Qwen4 generation with a direct verifier

[Issue #199](https://github.com/arathi-research/infer-engine/issues/199) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8202338820) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/53c595e26bb1dfbc13703a79823b3f3b316904ec) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52635093505)

**Retain the offline diagnostic.** All three executables rebuilt byte for byte, and both diagnostic tokenizers matched the reference on five requests. No model generation, device grants or GPU launches; service interruption **0 s**. No timing, host or serving change. Earlier results, including [#197’s timing rejection](public-197.md), stand.

## What the two drivers can compare

The [ordinary CLI](../../../README.md#build-and-run-the-standalone-engine) keeps optional boundary tracing without a new direct OpenSSL dependency. `infer-diagnostic` observes the same Runtime. `infer-reference` drives the verifier through a separate control loop; link maps and symbols show neither `Runtime::generate` nor upstream `generate.cpp.o` in that executable. Both share the [pinned Strata backend](https://github.com/arathi-research/Strata/tree/3c7556d8b940b6547927767161afed78926ca7e6), not independent kernels. Agreement would not establish parity with deployed Strata.

Both diagnostics require guarded inference and disable the bitplane output path. The actual output weight descriptor was 2,048 × 248,320 Q6_K (type 14). Before commit, each choice requires a fully materialized, finite FP32 logit row with the greedy pick at its maximum. The comparison checks the entire row by digest, not just the winning token. It compares routing, choices and committed boundaries only while input histories agree. A row alone proves neither commit nor device completion.

## What ran offline

- **Real inputs, tokenization only.** Ten chat and three raw tokenizer cases passed; the reference renderer matched 14 prompts. Both executables matched the frozen arithmetic, unrelated marker, reset repeat, one-token limit and single-turn library repair requests: **56 / 45 / 56 / 56 / 1,036** prompt tokens. The marker length is fixture-specific. These are separate requests: 1,249 input tokens plus 841 allowed output tokens bound each arm to 2,090 rows, not one long conversation.
- **Synthetic state and numerical evidence.** CPU fixtures exercised widths 1/7/8/9/15/16/17, 128K and near-256K tapes, both stops, immediate and capped termination, stale or partial output, commit and fence failures, and replay divergence. Python hashed all 993,280 bytes of a synthetic logit row and matched the digest in the 124-byte C++ record. These checks observed no hardware routes or fences and establish no long-context correctness.
- **All coding scores were synthetic.** Six sandbox checks on three supplied patches distinguished the gold patch (both checks), broken patch (neither) and near miss (primary only). Fabricated end-to-end receipts exercised four more sandbox checks, seal tampering and numerical divergence. No model-generated repair was scored. Fixtures exposed two errors, now fixed: accepting two four-token windows in place of one eight-token window and confusing grader and manifest digests.

## Reproduction

Follow the [single-session guide](../../../research/qwen4/README.md#single-session-diagnostics) and [host-only commands](../../../research/qwen4/README.md#build-and-check-on-the-host) at the measured revision. `make -C engine test` (including the C++/Python trace bridge), `make -C engine test-head`, CLI guard checks and 94 focused Python tests passed. Diagnostics were clean for 13 C++ units and 14 Python files. Two clean output roots produced these identical images. Eight pinned library inputs were rechecked; the linker extracted members from six. Metadata stamps matched for 11 bound inputs, including profile and tokenizer assets; this was not a full weight rehash.

| Executable | SHA-256 |
| --- | --- |
| `infer-engine` | `1ef8d86a70179c2d7525c73e880d1f2ac59bf2e83aeb4832b17e6bc3b568aded` |
| `infer-diagnostic` | `81adf6dbea9ff25635be263364ea993e7b527d7c9a85b99241c73d76d48f5ff4` |
| `infer-reference` | `a4328a5c1f3c49a55c10e5516a6c90f97a3aef88e1be35c3ed73ad0f99d38631` |

## Next device decision

Keep prefill and handoff blocked. With separate authorization, test whether unforced generation agrees in four fresh processes (reference → Runtime → Runtime → reference), including the arithmetic repeat after unrelated state. Use one greedy `q4_lite` session per process, 262,144-token capacity, no draft, 13 CPU workers and 4,096 ranked placements across 40 layers with eight of 256 experts per token per layer. Stop at the first discrepancy; only grade the freely generated repair if all four runs agree and the reset and cutoff controls pass.
