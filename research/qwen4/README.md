# Qwen4 experiments

Historical issue, PR and commit records referenced below remain private.

The single-session target is `qwen4-256k` on the serving host. Start with the [results index](../../docs/research/INDEX.md) and [storage map](../README.md). Historical `run_phase*` and `run_strata_*` drivers describe earlier configurations; they are not the current picker entry point.

The evaluation fixtures included here are public benchmark material, not unseen or private tests for future evaluations. “Held-out” and “hidden” describe their separation from model feedback during the historical runs; they do not imply present-day secrecy.

## Single-session diagnostics

The [standalone engine](../../README.md#build-and-run-the-standalone-engine)
loads one model. Ordinary batch requests reset its session and do not share
a conversation. The separate opt-in typed session mode can reuse scoped
prefixes or append within one private process; see the
[engine instructions](../../README.md#build-and-run-the-standalone-engine).
Neither mode resets a serving session, changes the picker or reserves a GPU.
The checks below run on the host without inference.

### What the engine commits

The greedy verifier consumes up to eight prompt tokens per window, then
one token per decode step. A prediction is not yet a committed input.
The trace records each window's inputs, predictions and queued commit;
only the request's final **fence** confirms that the commits completed.

For a prompt of `P` tokens and `V` visible output tokens:

- **Stop:** `P + V` inputs are committed. The predicted stop token is
  reported as `stop_id`, not included in the visible output or fed back.
  Nothing is pending.
- **Length or context limit:** `P + V − 1` inputs are committed. The last
  visible token is **pending**: it has been returned but not consumed.
  With a one-token cap only the prompt is committed. A tie between the
  output cap and context limit is reported as `length`.

A continuation must consume the pending token exactly once at the committed
position. The trace itself is not a checkpoint or a resume API.

### Private boundary capture

`infer-engine` writes no trace by default. `--boundary-file PATH` and
`--boundary-id HEX` are a pair, accepted only for `--guarded` inference
with `--requests-file`, never with `--tokenize`. Each request needs a
nonempty prompt that leaves room in context and its own `max_tokens`;
batch mode rejects `--raw` and a global `--max-tokens`. The whole batch
is checked before the first grant. **There are no standalone grants.**
Only an authorized external controller can manage the guarded exchange.
Neither flags nor a binding ID confer permission.

`HEX` is the 64 lowercase hexadecimal digits of the SHA-256 binding from
[native_boundary.py](native_boundary.py). It binds the expected model,
source, executable, policy, context, expert placement and ordered tokenized
requests. The controller must independently authenticate the plan and
the complete output and evidence files. Keep them private: even fingerprints
and token IDs can identify content.

Use new filenames in an existing private directory without symlink
components. Files are created exclusively, owner-only, after both startup
grants. Capture leaves the ordinary JSON result rows unchanged.

- **Boundary v1:** `PATH` is a bounded JSON Lines trace (32 MiB total,
  16 KiB per line) with request generations, windows, fences and a final
  close record. It requires the actual eight ordered expert choices and
  CPU/GPU assignments per input at each of 40 layers. Full residency
  (`--expert-slots 10240`) is rejected for capture: the zero-doorbell
  path can skip every dispatch callback. An all-hit layer is valid if
  observed; missing routes are never inferred from the placement map.
- **Optional diagnostic binaries:** `infer-diagnostic` observes the
  ordinary runtime. `infer-reference` drives the same low-level verifier
  independently, not through that runtime. Inference in either requires
  guarded boundary capture, 262,144 context, 4,096 expert slots and 13
  workers. Both reject inherited `STRATA_*` overrides and disable the
  bitplane head. Neither uses draft decoding or forces a continuation.
- **Head v1:** both diagnostic binaries also create `PATH.head` (`NHD1`)
  with the same binding. Before commit they check each greedy pick against
  the full finite row of 248,320 logits and fingerprint its little-endian
  FP32 bytes with SHA-256. Only the materialized, unsplit, single-device
  native Q6_K output head is supported. The batch budget is 8,192 rows,
  conservatively counting prompt tokens plus requested output caps.
  A head record is not proof of commit.

A failed verifier, callback, commit, wait or capture invalidates the run.
Do not reuse the failed session. Both diagnostic files must close
successfully before the final guard
exchange. Reject partial files, missing fences, mismatched bindings or
failed exits, even if a reply was printed. Compare output, trace and head
together only up to the first divergence on identical input history.
Matching text alone can hide a numerical difference. These observations
do not establish GPU performance, kernel identity or long-context quality.

### Build and check on the host

Run from the repository root. The first target needs C++20 and Python 3,
not Strata, CUDA, a pack or OpenSSL. It covers both generation paths,
routing, typed requests, session replay and the C++ trace writer with
its Python reader. `test-head` is also CPU-only. It and the optional
`diagnostics` build need OpenSSL development headers and `libcrypto`
for the logit fingerprints; the ordinary engine does not.

```bash
make -C engine test
make -C engine test-head
```

For the linked executables use the [root build prerequisites](../../README.md#build-and-run-the-standalone-engine)
and absolute paths. The input preflight needs Python 3.11 or newer.
`PACK` is the matching prepared pack. Keep devices hidden and pass the
Strata paths to Make, not as exported `STRATA_*` overrides to the binaries.

```bash
export CUDA_VISIBLE_DEVICES=''
make -C engine all diagnostics OUT="$OUT" STRATA_SRC="$STRATA_SRC" \
  STRATA_BUILD="$STRATA_BUILD" CUDA_ROOT="$CUDA_ROOT"
python3 -B engine/test_diagnostic_cli.py \
  "$OUT/infer-diagnostic" "$OUT/infer-reference" "$PACK" "$OUT/infer-engine"
python3 -B research/qwen4/test_native_inputs_host.py \
  "$OUT" "$PACK" "$STRATA_SRC" "$PACK/expert-profile-40x256.bin"
python3 -B research/qwen4/test_native_comparison_host.py \
  "$PACK" "$STRATA_SRC" "$PACK/expert-profile-40x256.bin"
```

The CLI check rejects invalid options and denies the first grant. The
input preflight checks both diagnostic executables' `--tokenize` output
against the reference for five requests using the complete expert profile.
Without optional trailing `SOURCE_SHA MODEL_SHA` arguments it uses synthetic
source and model identities. The comparison test exercises offline replay
and the coding sandbox with fixture evidence, not a model response.

## Offline checks

From the engine checkout on the serving host, set `INFER_DATA_DIR` to the canonical shared data root described in the [storage map](../README.md), with the installed runtime, tokenizer and sealed deployment helpers available:

```bash
python3 -B -m unittest discover -s research/qwen4 -p 'test_deep256*.py'
python3 -B research/qwen4/deep256_ncu.py  # pinned binaries and sections only
```

These checks don't reserve the GPU. `test_qwen4_efforts.py --live` is a separate **live** OMP tool-call test, not part of offline discovery.

### Distinct native project repairs · public 213

[The comparison](run_native_repairs.py) uses six different repairs per project,
with an arithmetic reset between projects. The first request pays to save the
shared file prefix. Each of the next five starts a new private branch. The
cold control uses the same prefix boundary but never saves an image. The
[decision](native_repair_result.py) charges all 13 replies plus one primary
and holdout check per distinct answer, including failures.

To verify a completed run on its original host, use the published decision
file hash and the original private run directory. This does not start a
worker, reserve the GPU or run the grader again.

```bash
python3 -B research/qwen4/run_native_repairs.py replay \
  --run "$RUN213" --decision-sha256 "$DECISION_SHA256"
```

### Native checkpoint payback · public 215

[The payback comparison](run_native_payback.py) varies the saved prefix,
not the repair prompts. The first request includes the cost of saving;
the next two use distinct branches. Compare the cumulative cost after one,
two and three tasks at each cut. The revision-only miss and return to the
original revision are correctness controls, not additional solutions.

To check the original evidence without reserving the GPU or regrading:

```bash
python3 -B research/qwen4/run_native_payback.py replay \
  --run "$RUN215" --decision-sha256 "$DECISION_SHA256"
```

### Native GDN placement · public 217

[The guarded comparison](run_native_gdn.py) gives both workers the same
saved-prefix requests. Only the recurrent state moves to VRAM. A restore
must pass a source integrity check and an exact destination comparison.
The 512 MiB cache budget covers both memory tiers. Device mode permits one
immutable snapshot and refuses unsupported placement rather than silently
selecting the control.

The additional session fields report the selected `gdn_mode`, measured
`capture_ns` and `restore_ns` (including a missed lookup), current
`gdn_device_bytes`, and per-request `gdn_d2d_bytes` and `gdn_status_bytes`.
`captured_bytes` and `restored_bytes` count host payload transfers, not
device-local copies or status words. Replay checks the sealed results
without launching a worker or rerunning the grader:

```bash
python3 -B research/qwen4/run_native_gdn.py replay \
  --run "$RUN217" --decision-sha256 "$DECISION_SHA256"
```

### Native first prediction · public 219

[The fixed-placement comparison](run_native_first.py) keeps the 512 MiB
checkpoint in RAM. The only difference between arms is how many ranked
experts are resident on the GPU: 4096 in A and 8192 in B. Both use
`--session-gdn host --session-first` and the same saved-prefix requests.
The worker checks the full cache budget before allocation and checks actual
headroom after allocation and at request boundaries.

`session.first` reports unreused prompt windows by width, routed CPU and GPU
rows, distinct CPU expert jobs summed across layer-windows, and host wall
times through the first prediction. `dispatch_ns` (expert pool) and
`doorbell_ns` (waiting for layers to publish work) are **inside** `run_ns`;
do not add them to it. GPU work can overlap dispatch. The separate
`wait_ns` measures explicit commit fences, not total time stalled on CUDA.
The post-first interval is `elapsed_ns - first_ns`. These are worker
measurements, not client latency or per-kernel timings.

Replay the sealed result without starting inference or regrading:

```bash
python3 -B research/qwen4/run_native_first.py replay \
  --run "$RUN219" --decision-sha256 "$DECISION_SHA256"
```

### Native repair qualification · public 221

[The qualification panel](run_native_qualify.py) runs the same twelve
distinct repairs as [public 213](../../docs/research/epochs/public-213.md).
Both configurations now save and reuse the same prefixes in RAM. Only
the number of ranked GPU expert slots changes, from 4,096 to 8,192.
The full cost includes the reset, the failed repair and all twelve checks.
A faster total cannot hide a lost solve or a regression above 3% on
any repair's first prediction or checked reply.

Replay the private decision without another launch or grading pass:

```bash
python3 -B research/qwen4/run_native_qualify.py replay \
  --run "$RUN221" --decision-sha256 "$DECISION_SHA256"
```

This measures short, single-session work in the standalone engine, not
the picker, streaming, tool calls or a filled 256K context. A positive
result selects a candidate for those checks; it does not switch a preset.

### Native answer diagnosis · public 223

[Compare the three changed predictions](run_native_release.py) from
[public 221](../../docs/research/epochs/public-221.md). Each worker saves
a cold prefix and restores it before answering the same question a second
time. Stop generation immediately after the disputed token. The reader
checks the entire shared token history before comparing the two leading
scores, expert choices and sampled activation fingerprints. GPU residency
is checked against the ranked profile separately from expert identity.

The opt-in `--session-probe` requires `--session-first` and the same
guarded host placement. Its output is private diagnostic data. Neither
a stable change of winner nor a matching sample establishes a kernel
fault, answer quality or production speed. The original panel stopped
after A1 when two projects occupied the store together. Its reviewed
control is not a completed comparison.

### Native placement continuation · public 227

The [remainder](run_native_tail.py) accepts only B1, B2, A2. It requires the
unaltered [rejected A1](native_release_prefix.py), same-boot return and
identical diagnostic worker. Keep both evidence directories. These are
two interruption windows, not a continuous timing bracket.

```bash
python3 -B research/qwen4/native_release_prefix.py --run "$RUN223"
python3 -B research/qwen4/run_native_tail.py replay \
  --run "$RUN227" --decision-sha256 "$DECISION_SHA256"
```

### Native long-context retention · public 224

[The isolated retention ticket](run_native_long.py) exercises one 4,096-slot
worker, not the picker. Verify the signed-off 227 return and the two matching
4,096 controls before spending the ticket. The previous comparison stays
rejected. Render and cross-check 32,768, 131,072 and 250,000 actual input
tokens before admission. Test each cold retrieval separately from its
four-token private append. Only the short sibling controls can reuse a saved
prefix. No speed or deployment decision follows from this panel.

The worker limit is 5,400 seconds, within 5,760 seconds including 180 reserved
for recovery. All other grants are unchanged. Replay without a GPU grant:

```bash
python3 -B research/qwen4/run_native_long.py replay \
  --run "$RUN224" --decision-sha256 "$DECISION_SHA256"
```

### Private API canary · public 225

The [one-shot acceptance driver](run_native_canary.py) runs a separate
native executable behind an authenticated ephemeral localhost adapter.
It does not redirect the public endpoint. A bounded client checks HTTP,
SSE and worker token correspondence, an actual disconnect during prefill,
a busy second caller, a fenced reset, and two independent tool turns.
The client never executes a tool. Twelve fixes and one reset follow over
the same connection policy. Primary and holdout checks run only after
authenticated recovery and only on a complete, validated project panel
with clean host counters. A different generated ID remains a mismatch even
if the code passes. The 240-second worker uses a new 600-second grant
including 180 seconds reserved for recovery. No older grant is extended.

Replay checks the sealed wire evidence and stored grade, not another server:

```bash
python3 -B research/qwen4/run_native_canary.py replay \
  --run "$RUN225" --decision-sha256 "$DECISION_SHA256"
```

### Historical offline fixtures

Historical artifact locations are supplied explicitly, without defaults. Set only
the variables needed by the driver you are running:

- `DEEP256_REPLAY_PLAN`: epoch 28 plan file, required by the replay fixture and replay runner.
- `DEEP256_REPEAT_PARENT`: epoch 18 run directory, required by the repeat, history and replay runners.
- `DEEP256_HISTORY_PLAN`: epoch 20 plan file, required by the history runner.
- `DEEP256_HISTORY_BASELINE`: epoch 22 run directory, required by the history runner with `--split`.
- `DEEP256_RETRY_PRIOR_PLAN`: epoch 16 plan file, required by retry workload verification.
- `DEEP256_REPAIRS_PARENT`: original parent campaign directory, required by the repairs and retry runners.
- `DEEP256_REPAIRS_REFERENCE`: epoch 13 qualification directory containing `parity/` and `sweep/`, required by the repairs runner.
- `DEEP256_REPAIRS_SELECTIVE`: epoch 13 selective build's `strata` executable, required by the repairs runner.
- `DEEP256_PREFIX_AUDIT_PRIOR`: epoch 41 run directory containing `comparison/`, required by the epoch 43 prefix screen.
- `DEEP256_NANO_BASE_LAUNCH`: canonical absolute path to the original private epoch 63 `launch.json`, required for [Nano comparisons](run_deep256_nano.py) with `--mode`. It must be directly inside an `epoch63-XXXXXXXX` directory (eight alphanumeric characters) under `$INFER_DATA_DIR/qwen4-trial/optimization/`. Without `--mode`, the host runner uses the new run directory’s own `launch.json`.

These must refer to the original matching private artifacts; the existing hash
and identity checks still apply. Setting paths does not authorize GPU execution
or replace the exclusive GPU handoff.

### Packed Q8 projection census · public 59

With devices hidden, run `python3 -B deep256_packed_census.py "$RUN59" "$CAPTURE49"`
from this directory. Use a fresh private issue directory and the original released
device-planned capture. The census reads only the model header and index, checks
the loader summary, and disassembles the installed SM86 archive member. The
separate logical and physical histograms exclude warm-up and the terminal tool.
They describe verifier groups, **not** per-kernel execution counts or time.

### Cooperative T6 staging · public 60

`python3 -B deep256_stage_study.py "$RUN60" "$RUN59"` compiles an isolated
SM86 candidate with devices hidden and checks the installed object before and
after it. The comparison uses the [packed census](deep256_packed_census.py),
the actual scalar load and vector store widths, and all eight possible word
alignments. Sector requests and bank service rounds are **per CTA model
counts**, not device measurements. No installed header or binary is modified.

### One-row AVX-VNNI comparison · public 61

With devices hidden, use `python3 -B deep256_single_study.py build "$RUN61"`
for a fresh private build. `measure "$RUN61" --sha256 "$BUILD_HASH"` is a
**one-shot** on the approved idle host, after the draft checks pass. No other
builds or timed work may run alongside it. The shared switch lock does not
reserve the public endpoint. A client, pressure, paging, thermal event or
generation change disqualifies the run. Do not retry or use partial samples.
`replay "$RUN61" --sha256 "$DECISION_HASH"` recomputes the complete bracket
decision without running the probe. Times describe one dot function per
row, not pooled expert throughput or a model response.

### Packed Q8 Tensor Core mapping · public 62

Run `python3 -B -m unittest test_deep256_k16_study` with a C++20 compiler for
the portable fragment and reduction checks. On the pinned host with devices
hidden, `python3 -B deep256_k16_study.py "$RUN62" "$RUN59"` additionally
compiles the signed K16 kernel and inspects its SM86 SASS against the packed
census. The one-warp tile uses the stock lane-zero XOR order, not a single
K32 accumulator. The host model checks this order; it cannot establish CUDA
parity or throughput. There is no device launcher in this study.

### Recent-use singleton dispatch · public 67

With devices hidden, use `python3 -B deep256_reuse_study.py build "$RUN67"
--capture "$CAPTURE49"` to authenticate the native trace and select real
matrices. The offset plan stays private. Check the build digest before a single
`measure "$RUN67" --sha256 "$BUILD"` on the otherwise idle host. Stop if a
client arrives; do not score or repeat a partial window. Use `replay "$RUN67"
--sha256 "$DECISION"` on the sealed result without running any dots. The
middle slices preserve job order, not actual per-worker affinity or cache
residence. Timings are local to the singleton down projection.

### T6 launch bounds · public 68

Run `python3 -B deep256_bounds_study.py "$RUN68" "$RUN59" "$RUN60"`
on the pinned host with devices hidden. The sealed census and the rejected
cooperative build must both be intact. The study compiles one private
translation unit, checks the PTX launch directives for all packed Q8 widths,
then compares the two relevant SM86 kernels with stock and the prior copy.
A resource bound is not measured occupancy. There is no device launcher.

### Four-way K16 subtrees · public 69

Run `python3 -B -m unittest test_deep256_split_study` with a C++20 compiler
supporting `_Float16`. With devices hidden, use `python3 -B
deep256_split_study.py "$RUN69" "$RUN59" "$RUN62"` on the pinned host to
compare against the sealed census and single-warp baseline. The portable
proof exercises both incomplete and multi-tile rows. The compiler study
inspects the producer and deterministic join without launching either.
Count both passes and the intermediate traffic in any later device study.

### Native pool singleton comparison · public 73

With devices hidden, run `python3 -B deep256_pool_study.py build "$RUN73"
--capture "$RUN49"` to authenticate the writer cuts, seal the selected pack
ranges and link the private CPU pool probe. Check the build digest and stop
other local builds. On an idle host only, run `python3 -B deep256_pool_study.py
measure "$RUN73" --sha256 "$BUILD_SHA"` once. Client activity, paging,
throttling or a partial bracket invalidates the run. Never resume its samples.
Use `python3 -B deep256_pool_study.py replay "$RUN73" --sha256 "$DECISION_SHA"`
to rescore a completed receipt. Time per native pool call is not a token rate.

### Paced native pool comparison · public 79

Use `deep256_paced_study.py` with the same three commands, the original
`--capture "$RUN49"` and a **fresh** `"$RUN79"`. Do not reuse the stopped
#73 directory. Budget 180 seconds on an idle host. Each parity dispatch and
timed arm waits for a package reading at or below 60 °C, then wakes the
pool outside timing. The controller parks it for at least 100 ms between
brackets. The package ceiling remains strictly below 80 °C. Replay checks
the entire admission sequence and separates recent rows from this call,
the immediately preceding call and older calls on the same worker.
Stock admission remains strict. During the shared lease, the socket
observer accepts only complete backend pairs from the pinned read-only
exporter and history services. Unknown, mixed or ambiguous connections,
a busy slot or rising pressure invalidate the window. This samples activity;
it does not prevent new requests.

### Traffic-isolated native pool · public 83

`deep256_isolated_pool.py` accepts the same build, measure and replay commands
as #79 with a new private issue-83 directory. Verify the pinned plan, expert
ranges and executable before measuring. The operator must announce an outage
and confirm an idle host. A measurement temporarily pauses the two polling
collectors with an independent restart timer, takes both exclusive locks and
stops the public router while the original worker remains resident. Direct
backend clients still veto the run. The controller restores the listener
and collectors even on failure. Replay requires the new router and collector
generations and the same model invocation. Never resume the spent ticket.

### Packed T6 copy loop (public 74)

From this directory, with a fresh private issue-74 directory and the sealed
census, cooperative staging and launch-bounds controls:

```bash
python3 -B deep256_copy_study.py "$RUN74" "$RUN59" "$RUN60" "$RUN68"
```

This compiles the full translation unit with only the cooperative copy loop
rolled. It compares SM86 assembly at TPR8 and TPR32, checks launch constraints
across the template family and models traffic and resource limits for each
packed shape. No device is opened. Eligibility is not a timing result.

### Aligned split-K16 scales (public 75)

Run `python3 -B deep256_scale_study.py "$RUN75" "$RUN59" "$RUN69"` from this
directory with devices hidden and a fresh private destination. The builder
verifies the stock census and original signed split, substitutes an aligned
16-bit scale load in the producer, and links both producers with the same
join and the installed packed control. It runs only the portable host oracle,
including full K2048, T6, N512 and N8192 shapes and poisoned buffers. To run
the portable tests alone, use `python3 -B -m unittest test_deep256_scale_study`.

The sealed #75 comparison binary is parity-only. A successful process exit
is not sufficient; the owner checks the complete single-line device proof.

### Single-kernel Q8 projections and transfer bandwidth · public 87

From this directory, `python3 -B deep256_campaign_scale.py build "$RUN87"
"$RUN75" "$RUN59"` builds a private, device-hidden SM86 probe in a fresh
destination. It links the unchanged installed stock kernel, checks the
archived census and oracle and inspects the two candidate images. Admission
requires the exact executable in `deep256_q8_stream.sha256`, the full #84
replay and the same healthy stock generation. A fresh compile need not be
byte-identical. Never substitute a different build for an approved probe.

Only the authorized operator on the registered idle host may use `freeze
"$RUN87" --build-sha256 "$BUILD_SHA" --owner-sha256 "$OWNER_SHA"` and then
`execute "$RUN87" --plan-sha256 "$PLAN_SHA"` with this driver. Announce the
outage first. The listener closes during the probes, the two polling
collectors pause with timed recovery, and both must restart. The switch
lease covers the verified return to the original profile. **One ticket;
never resume or retry an interruption.** `DEEP256_CAMPAIGN_DIR` identifies
read-only evidence, not a budget or a restart target.

The second process repeats parity on every allocation before timing. It
compares one-node graphs on eight rotating N512 matrices and one N8192
matrix. Reusing the first N512 matrix is diagnostic only. The 64 MiB
device copies count both reads and writes. Projection rates count logical
packed weight bytes; neither measures actual DRAM traffic. Use
`python3 -B -m unittest test_deep256_stream_study test_deep256_bandwidth`
to check protocol and selection boundaries without accessing a GPU.

### Private Qwen4 graph dispatch · public 89

`python3 -B deep256_campaign_engine.py build "$RUN89"` uses the sealed
public 87 object, not a new CUDA compilation. It first reproduces the
installed executable, then builds the isolated graph wrapper twice. Only
the pinned binary can be measured. It substitutes CTA256 on packed Q8
T6/K2048 graphs at N512 and N8192. A launch sample is a witness, not a
count of all kernels executed. The public executable never changes.

With the reviewed revision, verified predecessor, green draft checks and
an announced idle window, the operator can use `freeze "$RUN89"
--build-sha256 "$BUILD_SHA" --owner-sha256 "$OWNER_SHA"` followed by
`execute "$RUN89" --plan-sha256 "$PLAN_SHA"` with the same driver. There
is one nonrenewable ticket. The 780-second limit includes 180 seconds for
recovery. The router closes and the two polling collectors pause with a
15-minute fallback. The host and worker guards stay active.

Four fresh workers run stock, candidate, candidate, stock. Each runs the
22 short writers and tool check, a cold retrieval near 240K, and six
independent transfer repairs sharing that checkpoint. Compare verified
short jobs/hour only with identical work and drafts. The long panel wall
time includes cold retrieval; warm reply latency and native decode exclude
it. A changed answer or lost solve disqualifies a speed claim.

After release, `python3 -B deep256_campaign_engine.py replay "$RUN89"
--journal-sha256 "$JOURNAL_SHA" --evidence-sha256 "$EVIDENCE_SHA"` checks
the receipts and recomputes the decision without making a model request.
Run `python3 -B -m unittest test_deep256_cta_engine test_deep256_cta_panel`
for portable dispatch, deadline, control and scoring checks.

### Fixed verifier inputs · public 91

This diagnostic separates the verifier's own predictions from an imposed
continuation. It uses the first coding task from public 89 and the existing
reference implementation, not a model answer. A single initial row is
followed by six-row windows. Each carries an anchor and five proposals.
Every second window changes the third proposal so that the next step
revisits rejected positions. The last commit stops at end of turn.

`python3 -B deep256_campaign_verifier.py build "$RUN91"` reproduces the
installed generator and binary before compiling the same diagnostic
generator twice. The stock-math link and the CTA256 link each have their
own required hash. Neither is the public worker. The latter records every
changed graph launch, not one in 32.

Use the same `freeze`, `execute` and `replay` arguments as public 89 above
with the verifier driver and its own private directory and fingerprints.
The nonrenewable 480-second cap includes 180 seconds for recovery. Start
two stock controls before either candidate, then finish with a stock
control. A difference stops the comparison. Captures contain raw tokens
and tensors only until local reduction. The private equality labels can
identify tokens; never publish them.

Offline replay checks the input tape, actual commit boundaries, unforced
choices, full FP32 logit and layer fingerprints, and graph dispatch on
each measured window. The final string is scripted; it cannot establish
quality or throughput. For CPU-only checks run
`python3 -B -m unittest test_deep256_verifier_rows test_deep256_campaign_verifier`.

### Prompt CPU sharing · public 93

Use the public 91 commands with `--track prefill-share` **before** the
action and a fresh private directory. For example:

```sh
python3 -B deep256_campaign_verifier.py --track prefill-share build "$RUN93"
python3 -B deep256_campaign_verifier.py --track prefill-share replay "$RUN93" \
  --journal-sha256 "$JOURNAL" --evidence-sha256 "$EVIDENCE"
```

The 480-second ticket includes a 180-second return reserve. This experiment
adds an observation at the synchronized prompt handoff. It records actual
expert assignments and compares all 192 final residual rows before looking
at the 85 verifier rows. The raw prompt and verifier captures are temporary;
keep the reduced position fingerprints private too.

D1 and D2 use stock prompt sharing. A1 and A2 use the same binary with
`STRATA_PREFILL_CPU_SHARE=0`. CPU work on decode misses stays enabled.
Different answers between settings are not repeat drift. Only proceed
to CTA256 (B1 and B2) and a closing stock control (A3) if both defaults
used CPU experts and the two disabled-share controls match exactly.
Keep sharing off for the whole projection comparison. Stop on its first
mismatch. Neither a forced answer nor a match qualifies a deployment.

CPU-only checks:
`python3 -B -m unittest test_deep256_prefill_series test_deep256_campaign_prefill`.

### Matched verifier timing · public 95

Use `python3 -B deep256_campaign_verifier.py --track verifier-step` with
the same `build`, `freeze`, `execute` and `replay` arguments as public 93.
Use a fresh private directory and the verified public 93 handback. One
480-second ticket includes the 180-second recovery reserve.

A1/B1/B2/A2 are fresh stock/CTA256/CTA256/stock workers with CPU sharing
disabled only for prompt processing. Time the synchronous verifier call,
not a whole reply. Disable layer dumps and collect original picks and
full logits **after** the clock stops. Compare them, including discarded
rows, to public 93 before scoring. The primary total covers windows 2–14;
report the single-row call and first six-row call separately.

Only A3/B3 add device timestamps around both projection widths. Their
interval union counts overlapping work once. These probes change graph
scheduling, so neither their times nor their coverage are speedup estimates.
A timing lead on this forced continuation does not qualify a serving change.

CPU-only checks:
`python3 -B -m unittest test_deep256_step_score test_deep256_campaign_step test_deep256_verifier_rows`.

### Replaying completed T6 comparisons · public 84 and 87

Use the published journal and evidence hashes for the corresponding run.
The #84 split-K16 comparison is read-only. Substitute `$RUN87` for the
single-kernel comparison.

```bash
python3 -B deep256_campaign_scale.py replay "$RUN84" \
  --journal-sha256 "$JOURNAL_SHA" --evidence-sha256 "$EVIDENCE_SHA"
```

The [public 80](../../docs/research/epochs/public-80.md) ticket is spent.
Use `audit-stop` instead of `replay` with the published journal and stopped
evidence hashes for this receipt. It authenticates parity, schedule and
drains, but cannot return timings, change the verdict or launch a probe.
`python3 -B -m unittest test_deep256_scale_events` exercises the portable
protocol and decision boundaries only; it cannot establish device parity.

### Offline decision replay

Run from this directory. No model, running worker, GPU, host configuration or
network access is needed. The command reads evidence and writes a single JSON
report to stdout. A rejected input exits nonzero without a partial report.

```sh
python3 -B run_deep256_decision_replay.py campaign "$RUN" \
  --evidence-sha256 "$WINDOW_SHA256" --journal-sha256 "$JOURNAL_SHA256"
python3 -B run_deep256_decision_replay.py routes "$DUMP" \
  --sha256 "$DUMP_SHA256" --windows "$WINDOWS" --source native --fraction 0.15
```

For `campaign`, use the original private run directory and the two independent
digests from [public 31](../../docs/research/epochs/public-31.md),
[public 32](../../docs/research/epochs/public-32.md),
[public 37](../../docs/research/epochs/public-37.md),
[public 39](../../docs/research/epochs/public-39.md) or
[public 41](../../docs/research/epochs/public-41.md). Keep its sibling campaign
journals in place, including the predecessor. They bind the frozen plan and
the previous release. This checks recorded work;
it does not regrade code, infer tokens or turn a rejected run into a valid timing.

For minimum-one, `campaign` reports GPU reads outside the lookup denominator
and the number of writers affected. The fixed share is an argument, not an
observed transfer. A complete window must reproduce the registered score
from its four panels and match the saved decision (`score_sha256`). A
rejected window can report counts for the released workers only, not a score.
If the last worker stopped on its first response, `rejected_warmup` reports
that request separately. It is not a writer panel or proof of the reply text.

`frontier` compares four cold starts at the same forced inputs. Positions
0–26 are short-prompt inputs, 27 is the final prompt token predicting the
first reply token, and 28 is the forced reply input predicting end of turn.
Layer coordinates are zero-based. Only the 39 tapped layer outputs are
compared; the last layer is not tapped. Agreement with the forced text is
measured **before** substitution. Never grade the forced reply. Native files
are transient; replay uses the sealed per-position and per-layer summaries.

For a route capture, `campaign` also
authenticates the private native dump and the return to stock serving. It
counts only the 22 writers, not startup, warm-up or the terminal tool.
`capture.writer_range` identifies the writer bytes (end exclusive) and
their SHA-256 for an independent `routes` run. Add `--split12` for the
epoch 37 layout: a 12-row verification window emits two six-row dispatches
per layer. Supply the logical window count to `--windows`. The miss histogram
counts each dispatch separately, as the native placement rule does. Without
`--split12`, the reader requires one dispatch per layer. Keep both files private.
`capture.screen` is a threshold for further research, not a speed estimate.

For `routes`, use an owned, sealed (0400), complete `STRATA_ROUTE_DUMP` with
its previously recorded SHA-256 and expected number of 40-layer windows. Set
`--source synthetic` for fixtures. The report compares planned assignments, not
actual transfers. It assumes fixed shares, no learned balancing, all layers
eligible and no helper or peer. See [the decision report](../../docs/research/epochs/public-35.md).

### Static expert residency · public 43

Run `python3 -B deep256_residency_replay.py "$CAPTURE" "$PROFILE"` with
the original public 37 directory and the stock STRP file. This is a
read-only CPU replay. It authenticates the capture, checks the ranking
against native residency flags and reports the candidate fingerprint and
held-out counts. It neither installs a ranking nor starts a worker.
The [registered split and decision](../../docs/research/epochs/public-43.md)
refer to dispatches, not distinct model weights or wall time.

The original capture **rejects** that static assumption. For the
[observed-state diagnostic](../../docs/research/epochs/public-46.md), run
`python3 -B deep256_profile_screen.py "$CAPTURE" "$PROFILE"` on the same
two inputs. Success reports a verified veto (`screen=false`), not a
successful candidate. `within` and `across` count changes between successive
observations of a pair, not swaps or bytes transferred.

### Native expert arithmetic · public 42

`deep256_campaign_arithmetic.py build "$RUN" "$CAPTURE"` needs a fresh
private issue directory and the original released public 37 capture. It
runs the CPU repeats in the device-hidden build sandbox. It does **not**
launch CUDA. Only the single-attempt `expert-arithmetic` campaign track
may launch the device comparison, with a matching forced-frontier parent.

For a released comparison use `deep256_campaign_arithmetic.py replay "$RUN"
--evidence-sha256 "$EVIDENCE" --journal-sha256 "$JOURNAL"` on the archive
host. Use the digests from [public 42](../../docs/research/epochs/public-42.md).
This verifies the frozen model, selection, program identity,
device handshake, paging and recovery receipts. The output is arithmetic
evidence, not a generation, context or performance verdict.

### Adaptive device witness · public 49

`python3 -B deep256_native_build.py "$RUN" --issue 49` reproduces the installed
object and executable, then links the private diagnostic twice with devices
hidden. Its pin is for this host and toolchain only. It never replaces the
installed engine. Only `run_deep256_campaign.py` on `adaptive-trace` may
start it, following the released `expert-arithmetic` journal, with the same
operator, grading, paging, lease and recovery checks. A fresh campaign or
an unrecorded attempt is not a substitute.

After stock has returned, `python3 -B run_deep256_decision_replay.py campaign
"$RUN" --journal-sha256 "$JOURNAL" --evidence-sha256 "$EVIDENCE"` verifies the
24 closed request boundaries and reduces the device-planned capture. Keep all
raw routes, maps, private binaries and run files local. Residency readback and
stream flushing make this a correctness witness, not a latency measurement.

### Chronological admission replay · public 50

`python3 -B deep256_adaptive_study.py "$RUN" "$TRACE" --journal-sha256
"$JOURNAL" --evidence-sha256 "$EVIDENCE"` takes a fresh private issue-50
directory and the [released device witness](../../docs/research/epochs/public-49.md).
The replay uses the same host compiler and standard library for native tie
ordering. It fails on the first disagreement, including a different prelaunch
slot, route flag, snapshot, ordered pick, landing age or request count.
Only routes are held fixed, not future residency. A transfer is counted once
on admission; the first later visible use credits the original admitting
request. The working-set and landing counters are not elapsed time.

### Native Q4_K down projection · public 51

Use `python3 -B deep256_matrix_shapes.py "$RUN" "$CAPTURE"` on a fresh
private issue-51 directory and the authenticated public-37 capture.
The two 128-group schedules preserve within-group order. GPU groups are
eligible only where rounding active rows reproduces the observed full cap.
These are host-planned shapes, not a reconstruction of current model traffic.

`python3 -B deep256_vnni_study.py build "$RUN"` creates private stock,
VEX VPDPWSSD and dispatch-counter binaries. Use `experiment` only with
the operator's idle lane; it does not stop or change the service. `replay`
checks the receipts and recomputes the gate. Pool intervals cover all expert
work; single-core down-only measurements diagnose, not replace, that result.

### Fused SM86 word-dot chains · public 52

`python3 -B deep256_campaign_matrix.py build "$RUN" "$CENSUS"` compiles
the private mode-8 sibling against the pinned installed sources and the
public-51 GPU mix. This is a device-hidden build. The emitted code must
show independent signed dot chains, not merely a different source.
Only the reviewed binary fingerprint and registered campaign driver can
admit `fused-ptx`. The synthetic fixture checks physical launch graphs,
all live quantized hidden bytes, scattered floats and padding before timing.
It opens no inference port.

After return use `python3 -B deep256_campaign_matrix.py replay "$RUN"
--journal-sha256 "$JOURNAL" --evidence-sha256 "$EVIDENCE"` to authenticate
the launch, clean drains, continuity, paired intervals and decision.

### Dense INT8 crossover · public 53

`python3 -B deep256_campaign_matrix.py build-dense "$RUN"` builds the
signed MMA and DP4A reference fragments offline. It links the installed
dense kernels without replacing them. The `dense-mma` campaign track
requires a matching sealed build and the same exclusive owner, release
and replay checks as `fused-ptx`. Do not launch the binary directly.

The unit is one K=2048, N=1024 IQ4_XS call, including activation quantization,
padding and all passes. T is the number of input columns, not agent slots.
Capture the default router separately from the forced MMVQ/TC brackets.
Read the exact bit counts alongside the numeric error: a faster dense
projection need not be bit-identical, and cannot qualify a grouped expert
replacement. For the interrupted public 53 receipt, use `audit-stop`
instead of `replay` with the published journal and evidence hashes. This
checks the device outputs and drains but never returns speed, writes a
decision or authorizes another run. A restart is not a verified handback.

### Native replay · epoch 31

From `research/qwen4`, run the portable tests (also in CI; the synthetic I/O test uses C++20 `g++` and `libcrypto.so.3`):

```bash
python3 -B -m unittest -v test_deep256_replay_fixture test_deep256_replay \
  test_deep256_worker test_deep256_worker_state test_deep256_worker_io
```

On the serving host only, check the branch-B split with the installed tokenizer, run the [CPU checkpoint and adapter gate](test_deep256_native.py), then build and freeze a private diagnostic **offline**:

```bash
set -e
umask 077
export CUDA_VISIBLE_DEVICES=''
python3 -B deep256_replay_fixture.py
python3 -B -m unittest -v test_deep256_native
RUN=$(mktemp -d "$INFER_DATA_DIR/qwen4-trial/optimization/epoch31-XXXXXXXX")
python3 -B deep256_worker_build.py "$RUN"
python3 -B run_deep256_replay.py "$RUN"
```

The [builder](deep256_worker_build.py) patches a private export of `~/dev/Strata` at `fcb3e827`, compiles serially with CUDA 12.8 headers and links pinned epoch 13 `q4_lite` archives. `build.json` binds the inputs and binary. The freeze checks the linked worker's private input parser for all five arms, not device parity. Keep the entire run private. Never install this binary or substitute it for the serving build.

Live `--execute` requires separate authorization, an exclusive guarded GPU handoff and recovery. One fresh worker per arm, one C1/S1/R/S2/C2 bracket, text only, host-authoritative K8V4 with draft, no retained checkpoints, no retries or timing claims. See the [native replay roadmap](../../docs/research/native-replay.md).

### Prefill cut · epoch 33

For #33, use the same offline commands with `epoch33-XXXXXXXX` in `mktemp`. The directory selects the frozen order **C1 T1 S1 S2 T2 C2**. C reads straight through; T splits at 20,017 without saving; S adds a synchronized snapshot there. No arm restores. Each pair must agree before comparing the cut (C/T) and capture (T/S). Grade the exact branch-B key separately; a length stop cannot pass. The same exclusive handoff and recovery rules apply.

### Short-tail dispatch · epoch 35

For #35, use the same offline sequence with `epoch35-XXXXXXXX`. The order is **C1 D1 W1 B1 B2 W2 D2 C2**. C is uninterrupted. At the same cut, D uses native dispatch, W selects verifier windows and B selects batched prefill for the remaining 32 cells only. No snapshots. Completed tail widths and the actual route must agree within pairs and between D and its corresponding forced control. The final prompt token stays in the verifier in all arms. Same exclusive handoff and recovery rules.

### Batch residual probes · epoch 37

For #37, `epoch37-XXXXXXXX` selects **B1 P1 P2 P3 P4 B2**. All six workers force a single 32-row batch after the same cut. Only P workers copy the last pre-cut residual and 32 tail rows from synchronized prefill callbacks. Compare private row hashes in prompt order, then the original final prompt and decode observations. A changing sampled row without a changing final prompt residual does not reproduce #35. The B pair tracks repeatability without extra readback. Same offline checks and exclusive handoff as above.

### Shared snapshot tail · epoch 39

For #39, run `python3 -B run_deep256_prefix.py "$run"` from this directory with a fresh private `epoch39-XXXXXXXX` directory on the optimization volume. Only after admission, `--execute` runs the guarded A1/B/A2 comparison. B leaves the last 512 characters of each explicitly shared snapshot out of the pin, not out of the prompt. The epoch 28 quality and reuse gates still apply. Screening also requires higher verified repair throughput than both controls and incremental first-writer reuse for every repair after the seed.

### Scoped reuse and hidden checks · epochs 41 and 43

The same prefix runner accepts `epoch41-XXXXXXXX` for pins limited to shared jobs, not private branch conversations. `epoch43-XXXXXXXX` adds [hidden checks](deep256_hidden_cases.py) for all four tasks whose submissions differed, including retries, and a [second coding workload](deep256_transfer_cases.py). Both use the same release and guarded handoff. A historical result requires the matching arm, task, attempt, prompt and answer hashes. Hidden checks count towards elapsed time but never steer retries. The two repositories have separate solve counts and throughput; neither can compensate for a regression in the other.

### Lazy repository loading · public 97

Run `python3 -B deep256_lazy_repository.py "$FULL_43" "$DIRECT_89"` here with
the original historical 43 and public 89 run directories. Set `INFER_DATA_DIR`
as above for the installed chat template and tokenizer. This is offline: no
service calls, new generations or GPU reservation.

Each task already contains its public contract and broken function. Start with
that task alone. Only a failed primary check can request the full repository,
using a fresh first writer rather than a retry conditioned on another answer.
Independent checks never choose the route. The screen compares every pairing
of the two stock controls from each study, separately for the 16 original and
six transfer tasks. It also checks whether an existing native checkpoint could
cover shared text without adding a split. `advance` means the estimates justify
testing the policy live, not that any projected gain has been measured.

### Localized retries · epoch 45

Run the prefix screen in a fresh private `epoch45-XXXXXXXX` directory. All arms use the scoped pins from epoch 43 B. Only the candidate changes the failed writer’s retry to [one exact edit](deep256_local_edit.py) against the original broken function. The same sandbox grades the reconstructed submission. A malformed edit consumes the retry. Compare verified rates per repository only when the first attempts match and both controls reproduce.

### Paired retries · epoch 47

Use the prefix runner with a fresh private `epoch47-XXXXXXXX` directory. Each of three fresh workers generates the first answer once per task. [Paired retries](deep256_shared_writer.py) use those same failures in whole/edit/edit/whole order, never feeding one retry into another. Each policy pays for the shared writer and its own sweep. Do not sum those four costs as actual elapsed time or select the best retry.

### Public contract examples · epoch 49

Use a private `epoch49-XXXXXXXX` directory for the same shared-writer comparison with whole-function retries throughout. Only X1 and X2 add a [worked example](deep256_contract_examples.py) for three previously unsolved tasks. The other failures are unchanged controls. Offline checks require examples to be distinct from grading inputs and to distinguish the reference from the broken function. Five additional route cases were graded without entering retry feedback in the historical run; the included cases are public.

## Experiment components

| Task | Source |
| --- | --- |
| Freeze a run, bracket candidates and evaluate retention | [Coordinator](run_deep256.py) · [Picker lease and recovery](deep256_host.py) |
| Render identical workloads and grade outputs | [Fixtures](deep256_fixture_pool.py) · [Panel](deep256_panel.py) · [Example validation](deep256_examples.py) |
| Measure the machine and interpret traces | [CUDA probe](deep256_probe.cu) · [Bounds](deep256_bounds.py) · [Trace analysis](deep256_traces.py) |
| Compare selection and row-scoring kernels | [Isolated build](deep256_build.sh) · [Scorer variants](deep256_rows_build.py) · [Graph parity](deep256_rows_parity.cpp) |
| Grade repository repairs and retries | [Repairs](run_deep256_repairs.py) · [Retry panel](run_deep256_retry.py) · [Repeatability](run_deep256_repeat.py) |
| Track order-dependent verifier output | [History and split driver](run_deep256_history.py) · [Epoch 24](../../docs/research/epochs/24.md) |
| Compare explicit repository prefix checkpoints | [Screen](run_deep256_prefix.py) · [Decision rules](deep256_prefix_gate.py) · [Epoch 28 blocker](../../docs/research/epochs/28.md) |
| Inspect GPU kernels | [Nsight Compute launcher](deep256_ncu.py) |

Use a new private run directory for new inputs. Existing manifests pin file identity as well as hashes. Never edit a frozen build, overwrite a receipt or run two GPU trials concurrently. The original `--run` campaign assumes its original control, not an arbitrary later deployment.

## Nsight Compute

Reserve an idle maintenance window. Both profiling modes temporarily take `:8090` offline and require interactive approval on the server. They profile `qsa_rows_bench`, **not** the serving process. Run as the picker owner, not as root.

```bash
cd ~/dev/infer-engine/research/qwen4
python3 -B deep256_ncu.py --attach wave164  # or --attach stock
```

Match the Windows Nsight Compute version to the pinned Linux CLI (2025.4.1). Wait for the listener message, then use **Interactive Profile → Attach**, with clock control **None**. The target listens on port 49152 for up to ten minutes. Keep the desktop scan range at 49152–49215. If the desktop scans the host directly rather than forwarding over SSH, the loopback-only target will not appear. Don't expose the profiler publicly.

For non-interactive collection use `python3 -B deep256_ncu.py --run` instead. It compares wide and split selection on the stock benchmark and prints a copy command after validating both reports. Open `.ncu-rep` in Nsight Compute and `.nsys-rep` in Nsight Systems. After a session check `~/dev/infer-deploy/bin/status` before resuming traffic.
