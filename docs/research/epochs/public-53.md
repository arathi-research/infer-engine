# Public 53 · Dense INT8 routing and numerical differences

**Crossover blocked.** [Issue #53](https://github.com/arathi-research/infer-engine/issues/53) completed its isolated device work, but the campaign could not reacquire the exclusive switch lock after restoring the service. It recorded a terminal unsafe return. No timing, speed ranking, crossover or promotion is admissible. A later independent check confirmed that stock is healthy; it does not change that verdict.

## What the device evidence establishes

The [signed PTX fragment](../../../research/qwen4/deep256_dense_mma.cu) emitted one `IMMA.16832.S8.S8`; its control emitted eight signed DP4As. Both agreed with the independent scalar integer oracle on **1,152/1,152** cells across nine cases. This does not imply identical dense results after floating-point scaling and summation.

The full calls used the **installed** IQ4_XS dense kernels at K=2048, N=1024, B6 enabled. Activation quantization was included on both paths in chunks of at most eight columns. Explicit MMVQ also chunked at eight; the Tensor Core path processed the entire width. Graph capture verified the unforced router separately at every width: MMVQ through T8, dense Tensor Cores at T9, T12 and T16. The two emitted K-split kernels used 39/40 registers and 8,576/14,976 shared bytes with shared loads and stores, one/two signed IMMA sites and no local loads or stores. The T6 B6 kernel used 121 registers, 4,608 shared bytes and 96 signed dot sites.

Two seeded fixtures per width passed guards, repeated execution, quantized-input equality and default-output agreement with the selected arm. The two forced paths differed in **79,110 of 114,688** FP32 cells. None of the differences were signed-zero only. All errors were finite and within the independent sum-of-absolute-terms bound. The table contains arithmetic diagnostics only, not a validated performance comparison.

| Width | Used / tiled columns | Different bits by cell | Max absolute Δ | Relative RMS Δ vs MMVQ | MMVQ vs oracle | TC vs oracle |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 1/8 | 1,510/2,048 | 6.10352e−5 | 1.030e−7 | 7.248e−8 | 7.797e−8 |
| T4 | 4/8 | 5,271/8,192 | 6.10352e−5 | 1.047e−7 | 7.227e−8 | 7.939e−8 |
| T6 | 6/8 | 8,267/12,288 | 6.10352e−5 | 1.057e−7 | 7.207e−8 | 7.985e−8 |
| T8 | 8/8 | 11,218/16,384 | 6.10352e−5 | 1.060e−7 | 7.234e−8 | 7.994e−8 |
| T9 | 9/16 | 12,683/18,432 | 6.10352e−5 | 1.057e−7 | 7.214e−8 | 7.984e−8 |
| T12 | 12/16 | 17,128/24,576 | 6.10352e−5 | 1.049e−7 | 7.123e−8 | 7.941e−8 |
| T16 | 16/16 | 23,033/32,768 | 6.10352e−5 | 1.053e−7 | 7.138e−8 | 7.972e−8 |

T is input columns, not agent slots. In the [device-planned trace](public-49.md), T6 accounted for 806 of 1,085 logical coding decode steps. Only six were T12; no other observed coding width reached nine. This counts logical steps, not eligible dense calls. [Physical grouped expert work](public-51.md) topped out at six entries per expert. The additional [T6 diagnostic](https://github.com/arathi-research/infer-engine/issues/53#issuecomment-8111248787) followed the original six widths so their launch offsets did not change. The rotating weight set was 106,954,752 bytes against 6 MiB L2. The registered 32 warmups and twelve stock/TC/stock triplets of 128 calls per width cannot supply a valid confidence interval after the stop.

## Failure, recovery and future runs

The measured revision was `cb282719d540d72b8c97408880a3910144dc648f` ([draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52054723640)). The no-listener process exited cleanly. The two ten-sample drains, worker ownership, zero host swap traffic, no OOM and fresh model/router invocations were independently reconstructed. The failure occurred **after** the original exclusive lease was dropped, before final stock verification obtained another one. The competing holder is unknown. There is no final verification receipt or accepted decision. The 51.456 s interruption brings the campaign to 1,891.529 s; the nominal 3,508.471 s balance cannot be used.

A separate read-only check reacquired the switch lock and verified the fresh original Qwen4 256K invocation, idle API and GPU lane, alias, picker, router, sealed sync and monitors. The [forward-only fix](https://github.com/arathi-research/infer-engine/commit/cc6f01b4db88150b7f18e075dce6cd299a4e4be8) keeps the original lease through verification and receipt creation. A real temporary-file lock test proved a shared request cannot enter until the proof is complete. A changed generation still fails closed. No retry, historical receipt edits, deployment or new live qualification.

[Offline `audit-stop` procedure](../../../research/qwen4/README.md#dense-int8-crossover--public-53) verifies the stopped journal, terminal state, predecessor, launch recipe, device evidence and drains without scoring or returning timing samples. Ordinary replay rejects this receipt. Neither [the interrupted CPU experiment](public-51.md) nor [the slower grouped GPU variant](public-52.md) qualified for the conditional end-to-end bracket. This dense diagnostic was not a grouped finalist.

| SHA-256 | Value |
|---|---|
| Probe | `9e8f59b4120f8bd305d673306599b1ab454039158c2bda6f4caa40bc179e564d` |
| Build | `425a8d059ab782301f5f76fdfe0b5388ce9fc5cacd8a3e64a5042a4b561d6e5e` |
| Plan | `84d02531f67cfaee879cf3397ddae0f0b0264b349dca26a84d499a6fca818966` |
| Payload | `6cf9e97e03c547ae2fb0394f35a759fb5db4355f8b36ef3b7dd07edaf3ae0423` |
| Journal | `b68414a0c5f470b6a93630c57a7262a42a89e94664975965bafc155c455c7a6e` |
| Stopped evidence | `da46abed3c155bba1e8364d9630644bcf233aba4508a78ffa7314febb9cbc792` |
| Supervisor log | `a8674a8999aaea74bdbc5e890ae14e2aa014381779bf582d856b66c25c25645a` |
