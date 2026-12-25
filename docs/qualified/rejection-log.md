# Qwen4 candidates not promoted

Historical results on the serving host. The context-retention report is stored on the
host at `$INFER_DATA_DIR/qwen4-trial/optimization/reports/qwen4-context-retention.md`.

| Candidate | Observed result |
|---|---|
| Strata 512K (`UD-IQ4_XS`) | Loaded and passed near-full needle retrieval, but recalled **0/3** planted secrets across turns. No 768K or 1M probe. |
| Unsloth `UD-Q4_K_XL` at 256K (llama.cpp) | Matched the Strata quality and recall checks but decoded short code at ~75 tok/s versus ~321 tok/s for the Strata comparison. |
| Strata fused-batch MTP | Flat acceptance in the A/B experiment; no promotion. |

A large allocation or a successful single retrieval did not establish
multi-turn retention. For long sessions use [the single 256K preset](presets.md);
the four `qwen4-coder` slots each have a separate 128K limit.
