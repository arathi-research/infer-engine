# Public 73 · Full native pool crossover

[Issue #73](https://github.com/arathi-research/infer-engine/issues/73) · **Blocked at the package temperature gate.** Bitwise parity passed. There is no complete timing frame, no winner and no change to the deployed model. The [single-core result](public-67.md) must not be extrapolated to a 13-worker pool.

## What ran

On the Core i7-14700 the [probe](../../../research/qwen4/deep256_pool.cpp) pinned the native pool and participating host to 14 distinct logical CPUs across both core types. It linked the installed CPU archive and wrapped only the native down-row entry. All three arms ran full `run_split_multi_native` calls, including native IQ4_XS gate/up, intermediate quantization, synchronization and wider rows. F uses two-block AVX-VNNI on eligible K512 Q4_K × Q8_K singleton ranges. R does the same on misses but selects generic AVX-VNNI on a recent P-core occurrence or stock on a recent E-core occurrence. A worker tracks its two most recent singleton ranges by expert blob, including duplicates. New slices, writer changes and wider ranges reset it.

The [study](../../../research/qwen4/deep256_pool_study.py) reconciled the [device-planned trace](public-49.md): 22 writers, 5,442 nonempty CPU dispatches, 6,625 jobs, 7,590 token assignments and 5,900 singletons. Physical dispatch boundaries, co-occurring widths and order were preserved. Inputs used the original weight slices for 241 distinct experts and seeded synthetic activations. Each primary was the middle 128 nonempty calls in its stratum. Controls used 32 calls per width 1–8, either repeating one expert or rotating 32 experts (52 MiB versus 33 MiB LLC).

| Untimed parity pass | Calls | Jobs | Token assignments | Singleton output rows | Wider output rows |
|---|---:|---:|---:|---:|---:|
| Writers 1–16 | 128 | 159 | 185 | 290,816 | 88,064 |
| Writers 17–22 | 128 | 134 | 138 | 268,288 | 14,336 |
| Warm and rotating controls | 512 | 512 | 2,304 | 131,072 | 4,587,520 |

Both alternatives matched stock bit for bit across **5,380,096 output cells per arm**. Inactive outputs and guards were intact, dispatch counts reconciled, and 128 synthetic arithmetic and fallback checks passed. The linked stock/generic/K512 bodies had 0/8/16 VEX YMM word-dot sites.

On the untimed pass R chose a recent path on 56.56% and 64.43% of singleton rows in the primary strata. Even the rotating width-one control had 66.70% recent rows: workers can claim several ranges of the **same call**. These are schedule-dependent counts, not measured cache hits or evidence of cross-call reuse.

## Stop and decision

The registered design required 17 complete S/F/R/F/S brackets per case and a 5% primary win in both strata, above drift with paired lower limits above one and no secondary loss over 3%. The observer stopped the timed subprocess at the package temperature check (strictly positive and below the sensor's 80 °C maximum). It did not persist the triggering temperature. The subsequent package reading was 54 °C; package and core throttle counts were zero. This is a temperature guard stop, **not** evidence of thermal throttling or a speed regression.

The only saved frame is the untimed check, with empty samples in all 18 cases. No timing decision was generated. The attempt was not resumed or repeated. The original 262,144-token model stayed in place. No GPU work or model requests were made by the experiment.

Before another pool experiment, preregister a paced design: park the spinning pool between complete brackets, log measured package temperatures and cool outside timing, retain the same cutoffs, and distinguish repeated ranges within one call from reuse across calls. Do not mix new timings with this run.

| Private evidence | SHA-256 |
|---|---|
| Selected schedule | `2777c32e35eb0a2528bffa10994f8fea97dc2f2e1d9f55677a178d7a0bc780f8` |
| Sealed build | `ea556f998db8f3a33b2f7d1f9b554797efa28d8670f33f616485b10e645fe823` |
| Untimed frame only | `61716cdaf4eb06b81b8077241ff328d7cc9642a9aebe9dba38fb8406742d3d5e` |
