# Public epoch 6 · Same-snapshot private history isolation

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Preregister the **isolation-only** screen: three fresh workers, unpinned / scoped / unpinned, 34 calls each after warm-up. Keep the 33,570-token resolved cut, six independent sibling rounds, private-history and edit controls and the original paired gates below. Stop on a wrong marker. The 530 s minimum fits the 540 s work allowance; 180 s more are reserved for recovery. No coding-rate, confirmation or deployment eligibility from this diagnostic.

**Blocked in the unpinned control.** [Frozen source](https://github.com/arathi-research/infer-engine/commit/0b421f89f91fde2aadae2e5f64f8e6f664bbd850) · [reservation](https://github.com/arathi-research/infer-engine/issues/6#issuecomment-8102978988) · [handback](https://github.com/arathi-research/infer-engine/issues/6#issuecomment-8103022839). A1 passed warm-up and the seed, then failed exact private-key validation. The returned content digest did not equal the seed or any expected marker. This establishes an incorrect answer, **not** cross-history leakage or an effect of pinning. No scoped worker, second control or retry.

| Control call | Prompt | Reused | Maximum valid reuse | Output | First token | Reply |
|---|---:|---:|---:|---:|---:|---:|
| Cold seed | 33,836 | 0 | 0 | 24 | 8.819 s | 8.953 s |
| Private A, round 1 | 33,839 | 16,916 | 33,812 | 25 | 4.699 s | 4.872 s |

No sibling or resume sample, confidence interval or coding score exists. Over 24.51 s of worker sampling the processes averaged 1.34 CPU cores. Peak cgroup usage was 26,892 MiB. Minimum available host memory was 41,566 MiB and free VRAM 1,923 MiB. All 80 host samples were free of paging, with no worker swap or OOM. Verified ten clean release samples, the router and a new idle 256K stock generation. Charged 79.97 s including recovery, 269.69 s cumulative. No deployment.

The same 285 portable tests, 366 host tests, two root suites and offline profiler check cover this source stack. Partial receipt digest (reservation, finish, observer and arm evidence hashes): `9c7c0f37e3a05c8e1fc62d58cde70f0cb08e87c2d5d15f00d03ffc27f0fd3cee`.

## Original offline screen

**Blocked, offline evidence only.** [Issue #6](https://github.com/arathi-research/infer-engine/issues/6) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/0bb40e0e55e26cc3e822d99f321d9e4867d6d7bb). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

The installed tokenizer rendered 34 distinct requests, all byte-identical across policies. The 33,836-token seed and six siblings alone acquired an explicit candidate pin. The installed server resolver put the 512-character tail cut at token **33,570**. The first possible mismatch was 13,506 tokens into the head edit and 33,790 into the independent tail edit. Each of the 12 private continuations leaves 16 new tokens beyond the exact preceding assistant turn. These are validity ceilings, not observed cache hits. Opt-out requires zero reported reuse and does not imply eviction.

Each round alternates two private branches, one public sibling and both private resumes. A wrong marker halts the screen. Require each warm sibling to reach the resolved boundary and beat both controls, median latency at least 5% lower than the faster flank above drift, a paired lower bound above one and neither private median more than 3% slower. Draws resample complete triples and reselect the stronger control.

The 530 s allowance uses 20 s for handoff plus three 170 s arms: 137.8 s for the 34 calls, 3 s warm-up and the remainder for worker startup, release and settling. Epochs 28 and 43 supplied estimates, not evidence that these new histories would be fast. This cannot fit the additional two-repository coding bracket with independent grader reserves inside 540 s. Even a passing isolation-only screen would not be a coding lead.

## Verification

243 portable tests passed, including wrong markers, stale edits, cross-history cache counts, bad fingerprints, misplaced pins, a noisy timing bracket and slower private resumes. Checked all 34 actual pinned/control render pairs and token counts offline. Private offline receipt SHA-256: `ef7e5461292417da898136bb4b0dd07b4aee65add834a1123779df9b21f7569e`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
