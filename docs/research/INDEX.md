# Qwen4 research results

[Epoch changelog](CHANGELOG.md) · [Harnesses and tests](../../research/qwen4/README.md) · [Storage map](../../research/README.md) · [Qualified presets](../qualified/presets.md)

**Decision: keep `qwen4-256k` on the adaptive Dec 7 draft.** The combined CUDA changes improve long-context decode, but the adaptive build did not reproduce the original answers. The measurements below are experiments, not advertised picker speeds.

**Native runtime:** [The standalone Qwen4 CLI](epochs/public-189.md) generated four exact short completions without the Strata executable. [The same binary repeated all four](epochs/public-191.md), but both host windows saw swap-ins. Neither supports a speed claim. See the [checkpoint and CUDA replay roadmap](native-replay.md) for state parity before shared scheduling.

## Tracked epochs

[How to run an epoch](../../research/README.md#one-issue-and-one-pr-per-epoch) · [GitHub issue queue](https://github.com/arathi-research/infer-engine/issues?q=is%3Aissue+label%3Aepoch)

| Epoch | Decision |
| --- | --- |
| [1 · Request-local draft acceptance](epochs/1.md) | Retain production; no improvement over the existing optimized build |
| [3 · Adaptive expert exchange cap](epochs/3.md) | Retain 96; neither cap constrained the six long coding replies |
| [5 · Single-writer split QSA digit selection](epochs/5.md) | Retain production; faster top-k did not improve 240K coding latency |
| [7 · K8V4 attention query reuse](epochs/7.md) | Retain production; four-cell reuse sped up attention, not coding replies |
| [9 · Explicit example tracing](epochs/9.md) | Keep the original prompt; no extra solves and nine lost shipping checks |
| [11 · Bounded example generation](epochs/11.md) | Passed offline only; 35/36 assisted vs 6/36 raw across repeated tasks, one wrong function remained |
| [13 · Selective Wave164 verification](epochs/13.md) | Retain stock; 11.1% lower median latency at 240K, but answers diverged and only one of six tasks was fully solved across all arms |
| [14 · Deterministic repository repairs](epochs/14.md) | Retain stock; one of two selective runs cleared uncertainty, fused reset did not. Direct and reviewer both solved 7/8 |
| [16 · Review only failed repairs](epochs/16.md) | Blocked in first baseline. Fixed a repetition-guard false positive on aligned Python offline; no reviewer comparison |
| [18 · Failure-only review at 240K](epochs/18.md) | Blocked by one divergent retry. All six recorded batches solved 14/16 on the first attempt; no retry added a solve |
| [20 · Prompt lookup on a fixed 240K retry](epochs/20.md) | Retain lookup. Same 512-token answer on all 24 retries; stock took 12.4–12.8% less wall time than MTP alone |
| [22 · Request order and the 240K retry](epochs/22.md) | Swapping two preceding batches changed the final reply. MTP acceptance diverged before window width; every batch still solved 14/16 |
| [24 · Draft or verifier?](epochs/24.md) | Same MTP proposals, different verifier output in round 6, slot 3. Retain sealed Qwen4 256K for manual testing |
| [28 · Shared repository checkpoints](epochs/28.md) | Blocked: explicit pin reused 33,761 vs 16,893 tokens, but the second private sibling exhausted its 64-token budget. No trailing control or deployment |
| [31 · Immediate native replay](epochs/31.md) | Retain: immediate restore matched both segmented controls. Only uninterrupted runs exhausted 64 tokens; first observed difference at the final prompt residual |
| [33 · Isolating the prefill cut](epochs/33.md) | Retain: cutting without a checkpoint reproduced both exact answers. Adding capture changed no observed output. Uninterrupted controls hit the cap |
| [35 · Short-tail dispatch](epochs/35.md) | Blocked: native dispatch used verifier windows. Both forced-batch answers were exact but the final prompt residual differed between repeats |
| [37 · Forced-batch residual probes](epochs/37.md) | Retain: four probes agreed on the pre-cut row and differed on the first batch row. All six workers emitted the same exact answer |
| [39 · Shared snapshots with a fresh tail](epochs/39.md) | Retain: 14/16 repairs in 21.1 vs 43.9–44.2 s, but return latency regressed and repair signatures varied |
| [41 · Scoped snapshot reuse](epochs/41.md) | Retain: 2.07× verified repair rate, resume within 1% of stock, but candidate repair signature differed |
| [43 · Hidden checks and a second coding repository](epochs/43.md) | Retain: 2.05× and 1.28× verified rates with identical final solve sets. One extra retry, differing repair signatures and incomplete historical coverage |
| [45 · Local edits after a failed writer](epochs/45.md) | Blocked: 18/22 solves throughout, one gain and one loss. Five initial answers varied, preventing paired rate attribution |
| [47 · Shared first submissions](epochs/47.md) | Retain whole rewrites: matched retries confirmed one consistent regression and one intermittent gain from local edits |
| [49 · Worked examples on shared failures](epochs/49.md) | Retain ordinary retries: one initial answer benefited, but identical retry prompts sometimes changed verdict |
| [51 · Fixed writer trace](epochs/51.md) | Blocked before A1: available RAM below release floor. Original 256K service restored and verified |
| [53 · Fixed expert capacity](epochs/53.md) | Blocked: stable incorrect writer with lookup, variable lengths without it; B trace failed validation |
| [55 · Terminal acceptance](epochs/55.md) | Retain stock: 11 valid EOS bounds; writer variation persists without lookup, 0/24 warm passes |
| [57 · IQ4_XS AVX and PTX unpack](epochs/57.md) | Retain serving build. CPU rows took 14–28% less time with bit parity. SM86 code shrank by two instructions; not device-timed |
| [59 · Native AVX integration and SM86 unpack](epochs/59.md) | Retain sealed build. SM86 parity but no device speedup; AVX solved 7/8, only 1.36% faster than the faster control and answers varied |
| [61 · Mistral 5 Nano 128K screen](epochs/61.md) | Blocked by host paging. Mapped worker solved 5 of 6 completed repairs; tool and long recall unmeasured. Qwen4 restored |
| [63 · Mistral Nano direct I/O at 128K](epochs/63.md) | Retain Qwen4. Nano passed tool and 128,565-token recall, solved 7/8 repairs at 139 median generated tok/s. Zero worker swap |
| [65 · Nano and Qwen4 agent profiles](epochs/65.md) | Retain Qwen4 for speed. Nano solved 7/8 vs 5/8; cache and exact n-grams each improved verified throughput by 6.6% separately. Two independent 128K slots passed retrieval |
| [67 · Single-slot 256K and combined Nano profiles](epochs/67.md) | Both retrieved three keys at 260K+ tokens. Nano n-grams + 11 GiB solved 14/16 on first pass versus 11–12 for Qwen4. Retain Qwen4 for speed |
| [Public 3 · CPU expert prefetch](epochs/public-3.md) | Disabling lookahead made grouped work 3.74% slower. Retain default prefetch |
| [Public 4 · SM86 grouped Q4_K](epochs/public-4.md) | Full-phase parity passed. Two host page-ins after probe exit blocked timing and stopped the GPU queue |
| [Public 5 · Failure-only reasoning](epochs/public-5.md) | Low recovered 6/9 vs 1/9 on the first off sweep. Second control drifted and hit the token limit; no policy winner |
| [Public 6 · Private history isolation](epochs/public-6.md) | Unpinned control missed the first private marker after a correct cold seed. No comparison or attribution to pinning |
| [Public 7 · Grading overlap](epochs/public-7.md) | Overlapped 1.81 s but verified 12 vs 13 repairs, 0.957× the faster serial rate. Controls drifted; retain serial |
| [Public 8 · Two 128K agents](epochs/public-8.md) | Both streams overlapped for 1.91 s; the single slot sample showed no busy IDs. No coding rate or occupancy qualification |
| [Public 9 · Four 128K agents](epochs/public-9.md) | Installed profile matched. The 499 s bound exceeds the 420 s work allowance |
| [Public 18 · Composition and confirmation](epochs/public-18.md) | Reconciled four new serving attempts. No eligible single or pair among 21; keep stock 256K |
| [Public 27 · Retry routing](epochs/public-27.md) | Offline routing saved 11.7% of retry tokens on the complete control but lost a verified fix. Three serial decisions changed; retain current policy |
| [Public 29 · Draft stability](epochs/public-29.md) | All six starts solved 14/22. No drafting repeated every answer but lost two reference solves. One host swap-in invalidated timing; keep stock |
| [Public 31 · Fixed draft costs](epochs/public-31.md) | All six traced writers changed schedule. Stock solved 14/22 twice, fixed costs 13 and 11. One host swap-in invalidated timing. No combination |
| [Public 32 · Decode expert placement](epochs/public-32.md) | A 15% starting PCIe share sent zero of 7,817 nonresident writer routes to the GPU. Stopped after B1. Replay distinct misses per layer before another trial |
| [Public 35 · Offline decision replay](epochs/public-35.md) | Reconciled 132 writer requests and 11,533,760 routes. All 291 synthetic placement cases matched the native count rules. Capture real layer windows before testing minimum-one |
| [Public 37 · Native route capture](epochs/public-37.md) | No dispatch reached seven misses. Minimum-one would move 1,121 of 8,157 misses across 22 writers. Test separately; no measured speedup |
| [Public 39 · Minimum-one placement](epochs/public-39.md) | GPU read 68 of 276 misses on B1’s warm-up, but the reply failed the exact check. No candidate writers, no speed comparison. Keep stock |
| [Public 41 · Forced frontier](epochs/public-41.md) | Stable within both policies. Minimum-one changed scores at prompt position 1 and flipped the stop choice at 28. Retain stock |
| [Public 42 · Native expert arithmetic](epochs/public-42.md) | Input quantization already differs. All 32 cases stable within path; CPU vs CUDA final relative L1 1.7944%. Moving work is a numerical change |
| [Public 43 · Fixed-capacity residency](epochs/public-43.md) | Blocked before fitting: writer 1 dispatch 1,177 missed despite a resident startup rank. No transferable static control |
| [Public 46 · Native residency screen](epochs/public-46.md) | 1,329 pairs appeared both resident and absent. All 22 writers changed within request. No static bound or GPU screen; keep stock |
| [Public 49 · Device-planned adaptive placement](epochs/public-49.md) | 1,105 verified launches and 1,261 applied replacements; 24 exact request cuts. Chronology only, no timing claim |
| [Public 50 · Chronological admission replay](epochs/public-50.md) | Every selected gain was already ≥2.0. No transfer or CPU-work reduction; no serving screen |
| [Public 51 · CPU word dots and physical shapes](epochs/public-51.md) | Five native parity arms matched. A connection interrupted the pool bracket at 44/51, so no CPU speed claim. Shape census complete |
| [Public 52 · Signed DP4A in the resident expert path](epochs/public-52.md) | Bitwise parity, but shorter dot chains took 0.12% longer on the resident mix. Retain stock |
| [Public 53 · Dense INT8 routing and numerical differences](epochs/public-53.md) | Exact integer fragments, different FP outputs. Final verification lost the switch lock; timing blocked, original model confirmed independently |
| [Public 59 · Packed projection census](epochs/public-59.md) | 190 in-place Q8_0 matrices; 818 of 1,091 physical coding groups are T6. Installed kernel inventory, not timing |
| [Public 60 · Eight-lane activation staging](epochs/public-60.md) | Fewer modeled sector requests, but 54 vs 45 registers and a lower CTA bound for two widths. Retain stock |
| [Public 61 · Two-block AVX-VNNI](epochs/public-61.md) | P-core rotating time per row fell 17.62% vs stock, but warm time rose 4.21% vs generic. No blanket dispatch change |
| [Public 62 · Stock-order signed K16 MMA](epochs/public-62.md) | Portable FP32 parity and spill-free signed IMMA. Only 32 warps on the common 512-row shape; no device timing |
| [Public 67 · Recent-use singleton dispatch](epochs/public-67.md) | P-core time per row fell 16.35% and 15.09% vs stock. Only 3/384 recent matches; pool testing needed before integration |
| [Public 68 · Bounding T6 registers](epochs/public-68.md) | Five-block bound recovered the stock residency ceiling but introduced stack traffic in both kernels. Reject |
| [Public 69 · Signed K16 with four subtrees](epochs/public-69.md) | 512 vs 32 producer warps at N=512. Host parity and spill-free compilation passed; both launches need device validation |
| [Public 73 · Full native pool crossover](epochs/public-73.md) | Both alternatives matched stock on 5,380,096 outputs. Temperature guard stopped timing; no pool speed ranking |
| [Public 74 · Rolling the cooperative T6 copy](epochs/public-74.md) | One copy body without spills, still 54 registers and a lower K512/K2048 residency ceiling. Reject |
| [Public 75 · Aligned split-K16 activation scales](epochs/public-75.md) | 120 → 88 global load sites, 40-warp ceiling retained. Full-shape host parity passed; GPU parity and total two-launch time remain open |
| [Public 79 · Paced native pool and reuse age](epochs/public-79.md) | Only 145 of 335,589 recent rows came from earlier calls. Both alternatives matched stock; an unattributed connection blocked timing |
| [Public 80 · RTX 3090 split-K16 graphs](epochs/public-80.md) | Both producers matched stock bit for bit at N512 and N8192. A router connection during handback invalidated timing |
| [Public 83 · Traffic-isolated native pool](epochs/public-83.md) | All 306 brackets completed. Fixed saved about 1.1% against the faster stock control; both alternatives failed the drift and width gates |
| [Public 84 · Isolated RTX 3090 whole graphs](epochs/public-84.md) | Exact parity, 72 triplets. Alignment saved 10.46% over the original split at N512, but neither split won against stock at either width |
| [Public 87 · Single-kernel Q8 projections and transfer bandwidth](epochs/public-87.md) | The 256-thread kernel matched stock bit for bit and cut time by 5.77% at rotating N512 and 13.93% at N8192. Advance to an isolated engine test, not deployment |
| [Public 89 · CTA256 in the Qwen4 verifier](epochs/public-89.md) | Both widths ran at short and 240K+ contexts. CTA256 solved 14/22 twice versus stock 15/22 and 12/22. No matched draft workload or qualifying rate gain. Retain stock |
| [Public 91 · Fixed-input Qwen4 verifier](epochs/public-91.md) | Stock runs first differed at layer 9 on the last prompt row. The only changed pick was in a rejected tail. CTA256 did not run. Isolate CPU sharing during prefill |
| [Public 93 · Prompt sharing and Qwen4 verifier repeatability](epochs/public-93.md) | With CPU work disabled only during prefill, three stock and two CTA256 runs matched exactly on the same input. Time complete verifier steps under that control; retain stock |
| [Public 95 · Qwen4 verifier timing rejected by host paging](epochs/public-95.md) | All six workers matched stock. The host read 580 pages from swap, mostly during drains. No valid timing decision. Attribute page-ins before another comparison |
| [Public 97 · Lazy repository loading](epochs/public-97.md) | All eight offline projections cleared both cost gates, but two lost the same repair that stock fixed on retry. Retain stock |
| [Public 99 · Warm 240K siblings versus direct repairs](epochs/public-99.md) | Both controls solved one more task at 240K but missed the four-batch throughput target. Retain direct repairs by default |
| [Public 100 · A one-round draft brake](epochs/public-100.md) | Cutting the next draft after a miss risked 2.15–2.59% of accepted positions. Retain the current schedule |
| [Public 101 · Predicting the next CPU expert](epochs/public-101.md) | Prior CPU misses predicted only 13.5% and 6.8% of actual next-visit targets correctly. Reject speculative whole-expert reads |
| [Public 102 · An extra GPU tier for repeated CPU experts](epochs/public-102.md) | An extra 128 MiB covered over a third of CPU rows but needed more fills than jobs saved. Retain the current cache |
| [Public 103 · RAM backing for evicted GPU experts](epochs/public-103.md) | 2 GiB of incremental backing missed 960 cold evictions. Test retaining original weight backing at load, not a larger FIFO |
| [Public 104 · What native cache counters say about long requests](epochs/public-104.md) | No 240K+ rows among 887 observations. No estimate of warm coverage or engine latency ratio |
| [Public 105 · Calibrating independent checks on fresh repository repairs](epochs/public-105.md) | 12/12 reference repairs passed. Disjoint cases caught every partial repair missed by primary checks |
| [Public 106 · How many full-context revisions fit?](epochs/public-106.md) | At most three of six escalations preserve 25% input savings against eager first attempts alone in both panels |
| [Public 107 · Which subagent should run first on one slot?](epochs/public-107.md) | Scheduling alone falls below 10% even with a duration oracle; prompt order delays the first transfer fix |
| [Public 108 · Is a cached answer equivalent to rerunning the same repair?](epochs/public-108.md) | 6/28 changed answer fingerprints; one substitution direction lost three previously solved tasks |
| [Public 109 · One SM86 launch for two shared Q8 projections](epochs/public-109.md) | One grid, 40 registers, no spills, same bytes and six-block ceiling; advance only to isolated GPU parity |
| [Public 110 · The IQ4_XS signed-byte compatibility edge](epochs/public-110.md) | Widened VNNI matched scalar but diverged from AVX2 on the injected −128 edge. No dispatch change |
| [Public 111 · How much reuse fits in a CPU expert cache?](epochs/public-111.md) | 256 MiB fails the byte screen in both groups. 1 GiB crosses it in replay only; FP16 equivalence is untested |
| [Public 112 · Can we isolate paging during a private measurement?](epochs/public-112.md) | 60/60 quiet intervals reconciled. No live movement to attribute; keep the end-to-end guard |
| [Public 113 · Short-first repairs with and without feedback](epochs/public-113.md) | No valid speed measurement. Fresh fallback verified 24/24 task-starts on 19,302 inputs, but only three fallbacks ran |
| [Public 129 · Full expert RAM headroom](epochs/public-129.md) | Capacity screen passed on both starts. Full backing needs 6.09 GiB above the locked complement |
| [Public 130 · Twelve harder coding repairs](epochs/public-130.md) | Revised controls qualify: 12/12 gold, 12/12 broken detected, 12/12 near misses detected only by holdouts. |
| [Public 131 · Preserving a full retry after short-first failure](epochs/public-131.md) | No eager solves lost across eight historical crossings. The tightest input margin was 136 tokens. |
| [Public 132 · A static 2 GiB expert mirror](epochs/public-132.md) | Initial usage ties collapse to index order, saving only one third of removable returns. |
| [Public 133 · One independent public boundary per repair](epochs/public-133.md) | Extra public probes caught 5/6 near misses in each domain, with 12/12 reference passes. |
| [Public 134 · Native full-backing source integrity](epochs/public-134.md) | 120 tensor ranges and 120 sampled blobs matched exactly; live backing still unproven. |
| [Public 135 · Cold escalation budget on twelve harder repairs](epochs/public-135.md) | 8,192 fixed routing assignments: the three-extra-call prompt screen passed in each domain. |
| [Public 136 · Recompute adaptive admissions with full RAM backing](epochs/public-136.md) | The blocking selector kept identical maps and removed both writer groups’ return transfers. Automatic scheduling remains unmeasured. |
| [Public 137 · Short-first repairs on a harder mirrored panel](epochs/public-137.md) | Both fresh runs solved 9/12. The second needed insurance on the regression; timing rejected at return. |
| [Public 138 · Native full expert backing on the 3090](epochs/public-138.md) | Four complete panels, unsafe host write-out during B1 startup, no worker swap or timing claim. |
| [Public 139 · Public trigger regret on generated first answers](epochs/public-139.md) | No additional reroutes across 48 first answers. No silent failure denominator in either group. |
| [Public 140 · Cold cost requires matched work](epochs/public-140.md) | No cold-payback estimate: all four pairings failed timing and exposure requirements. |
| [Public 141 · What the hardest repair costs](epochs/public-141.md) | The insured settlement tail reached 1,365 outputs; one discordant task and no admissible latency comparison. |
| [Public 142 · Resident charges versus GPU expert capacity](epochs/public-142.md) | All charge deltas fit the 8 GiB cap; GPU expert capacity fell by 30.875 MiB on each candidate. |
| [Public 143 · When fallback alone exhausts the retry budget](epochs/public-143.md) | All 24 orders checked. Settlement exceeded its limit even without optional feedback. Retain the original service. |
| [Public 159 · Cold writes began before the worker was ready](epochs/public-159.md) | One B1 startup interval; 2,328 outbound pages unresolved below the user slice. |
| [Public 160 · Branch count missed the expensive retries](epochs/public-160.md) | Neither control-flow complexity nor a 512-token cutoff cleared both projects. |
| [Public 161 · Available RAM is not free huge-page capacity](epochs/public-161.md) | Only 6.12 GiB free in large blocks; one page-in with no direct reclaim or compaction. |
| [Public 162 · Select dependencies before the first call](epochs/public-162.md) | All three declared closures recalled; 1,410 of 6,681 source bytes selected. |
| [Public 163 · All five model inputs were cached](epochs/public-163.md) | 30.522 GiB resident in both passes; zero observed storage reads during either sweep. |
| [Public 164 · Twelve cross-file repair controls](epochs/public-164.md) | All twelve dependency oracles and 72 final isolated control grades passed after one fixture correction. |
| [Public 165 · A matched 9,379-slot loader comparison](epochs/public-165.md) | Both 9,379-slot plans fit historical bounds; a separate clean launch is still required. |
| [Public 166 · Context cost before the first answer](epochs/public-166.md) | 4,063 versus 10,532 cold input tokens; two full fallbacks per project still save at least 27%. |
| [Public 167 · Dependency selection missed a hidden repair](epochs/public-167.md) | Selected verified 11/12 versus full 12/12 twice; 72 requests, no paging, no default change. |
| [Public 168 · Equal capacity and no paging, but unequal work](epochs/public-168.md) | Zero paging with equal 9,379-slot capacity, but differing answers and draft work exclude timing. |
| [Public 169 · Low free RAM without observed reclaim](epochs/public-169.md) | Only 1.207 GiB free at first full-arena ready, with no reclaim or paging across either new window. |
| [Public 170 · Seven dependency rescues and one silent miss](epochs/public-170.md) | Seven repeated policy-file rescues, one transitive miss versus full; only 2/12 shorter outputs twice. |
| [Public 171 · Draft work diverges from writer one](epochs/public-171.md) | Fixed capacity still changed drafts on 22/22 crossed writers and left six tasks unstable. |
| [Public 172 · Unrelated source growth did not grow the selected prompts](epochs/public-172.md) | 4,063 versus 159,086 tokens at 16× inventory; all 24 ambiguous or broken requests fell back to full. |
| [Public 173 · Choose a better first call, not a blanket retry](epochs/public-173.md) | Keep full first: no tested retry policy met both solve preservation and the work limits. |
| [Public 189 · Generate text from our own Qwen4 executable](epochs/public-189.md) | Four exact short results in one process. One host swap-in before launch rejected the window; keep the original serving preset. |
| [Public 191 · Repeat native generation after scoped swap prevention](epochs/public-191.md) | All four outputs were byte-identical. Three host swap-ins, none charged to the native worker. Timing rejected; stock verified. |
| [Public 193 · Trace residual paging and limit verification cache growth](epochs/public-193.md) | Two new bursts were charged to the terminal. Same-byte verification added zero cold pages in the small control. Keep the host veto and stock service. |
| [Public 195 · Closed loader files as a native memory reserve](epochs/public-195.md) | Freed 931 MiB without reducing active mapped weights. Request contention and a subsequent physical reserve failure prevented admission; no interruption. |
| [Public 197 · Protect Qwen's resident pages during native qualification](epochs/public-197.md) | Released 2,010 MiB of unused cache. All four outputs matched. Four host page-ins outside the worker phase invalidated timing. Public return verified. |
| [Public 199 · Compare native Qwen4 generation with a direct verifier](epochs/public-199.md) | Retain the offline diagnostic. Both tokenizers matched five requests. All coding scores were synthetic; no device comparison or serving change. |
| [Public 201 · Single-session Qwen4 parity on the RTX 3090](epochs/public-201.md) | Four fresh GPU runs agreed at all 1,337 positions and the unforced repair passed both checks. Retain the cursor for prefill research; 256K serving restored. |
| [Public 203 · Batched prefill changes the final prompt scores](epochs/public-203.md) | All five final-prompt score vectors exceeded the 1% relative L1 gate despite identical output. Reject batched prefill; retain verifier and stock serving. |
| [Public 204 · Static expert residency exposure](epochs/public-204.md) | Offline CPU exposure fell with larger fixed maps, but all 245 windows still needed CPU; no live sizing or throughput claim. Retain explicit placement. |
| [Public 205 · Scoped native checkpoints and continuation](epochs/public-205.md) | All four workers agreed on 13 session controls. A 960-token cut reduced one repeated repair from 6.559 to 1.243 s; the first reply cost 1.1% more. Retain opt-in only. |
| [Public 206 · Paired shared-memory loads for Q8 projection](epochs/public-206.md) | Host oracle matched and SM86 compilation reduced shared-load instruction sites without changing bytes or the CTA ceiling. Device parity and timing unmeasured; retain lead only. |
| [Public 207 · Grouped AVX-VNNI scale handling](epochs/public-207.md) | T4 missed the 5% saving gate on both cores; T2 regressed 4.28% and 16.35%. Retain the existing path. |
| [Public 213 · Native checkpoints across distinct project repairs](epochs/public-213.md) | Across two projects, the slower checkpoint run cost 38.286 s versus 72.365 s for the faster cold run. Identical replies, 11/12 verified. Research lead only; stock restored. |
| [Public 215 · Native checkpoint payback by prefix and sibling count](epochs/public-215.md) | All four workers matched, including revision miss and return. A host swap read blocked timing and grading. Even the eight-token checkpoint captured 66.24 MB. Stock restored. |
| [Public 217 · Native recurrent checkpoints in RAM and VRAM](epochs/public-217.md) | GPU checkpoint time fell 83.73%, but the slower GPU run cost 1.51% more overall than the faster RAM control. All three repairs passed. Keep the device path opt-in; target time to first prediction next. |
| [Public 219 · Native first prediction with more GPU-resident experts](epochs/public-219.md) | Moving from 4,096 to 8,192 fixed slots cut first-prediction time 46.39% and charged reply time 44.56%. All 52 responses matched and three distinct repairs passed both checks. Advance to broader qualification; stock restored. |
| [Public 221 · Native production checkpoint on twelve distinct repairs](epochs/public-221.md) | Stop at 4,096 as the native reference. The 8,192-slot candidate changed three of twelve repairs, none in the smaller panel. No grading or speed comparison. Keep the original 256K service; isolate answer drift before rollout. |
| [Public 223 · Diagnose native answer drift at equal history](epochs/public-223.md) | All three 4,096-slot cold/restored pairs matched. A single-image accounting error stopped the comparison before B1. Verified the retained prefix offline; original 256K service restored. |
| [Public 224 · Native retrieval and private append through 250K](epochs/public-224.md) | All three retrievals passed. Two private words had an extra period. Host swap reads also blocked qualification. |
| [Public 225 · Native chat through a private loopback API](epochs/public-225.md) | All 14 API checks and 13 project/reset traces matched. Same 11/12 fixes passed. Verified clean return; not a public release. |
| [Public 227 · Control repeatability after a placement change](epochs/public-227.md) | Cold and restored winners repeated within each map. One host swap read during B2 blocked qualification. No 8,192 promotion. |
| [Public 231 · Two Glimmer coding sessions on one model](epochs/public-231.md) | Four workers and a coordinator passed on two 32K slots in 16.46 GiB. Single-slot 256K retrieval passed; no mixed n-gram throughput win. Retain Qwen4 256K. |
| [Public 233 · Glimmer coding and retained contexts on one RTX 3090](epochs/public-233.md) | One shared Glimmer target passed 1 × 256K, 2 × 256K and 4 × 128K, including 42/42 long-context facts. Both Qwen4 controls missed the required merge format. No speed ranking or deployment. |

[Strata CUDA sources](https://github.com/arathi-research/Strata/tree/main/engine/src/kernels/cuda) · [Frozen experiment tags](https://github.com/arathi-research/Strata/tags) · [Wave164 scorer](https://github.com/arathi-research/Strata/blob/archive/cuda/rows-wave164/engine/src/kernels/cuda/qsa_select.cu) · [Four-cell attention](https://github.com/arathi-research/Strata/blob/archive/cuda/k8v4-nc4/engine/src/kernels/cuda/qsa_decode_attn.cu). These are research snapshots, not the picker deployment.

## Long-context coding

RTX 3090, Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4 cache, speculative depth 4 and minimum probability 0.5. Each process grew one conversation through 40K, 80K, 160K and 240K tokens, then answered six coding prompts sharing 239,988 cached tokens. Medians include all six replies, not just correct ones. Each test used a fresh control, challenger, then another control.

| Routing and build | Decode (tok/s) | Reply time (s) | Correct examples / 192 |
| --- | ---: | ---: | ---: |
| Adaptive control before | 296.0 | 2.113 | 167 |
| Adaptive, wave164 + split | 321.3 | 1.976 | 166 |
| Adaptive control after | 295.2 | 2.167 | 167 |
| Fixed control before | 283.0 | 2.198 | 166 |
| Fixed, wave164 + split | 303.7 | 2.077 | 166 |
| Fixed control after | 279.8 | 2.223 | 166 |

All six runs passed 241/241 function checks. Only **one of six tasks** per run also had a completely correct example table. Recalculating examples with the [independent grader](../../research/qwen4/deep256_examples.py) does not change the raw score.

- **Adaptive:** combining the balanced row grid with `STRATA_TOPK_SPLIT=1` cut median reply time by 6.5% versus the faster control. Even the two controls differed in answer hashes. The example difference cannot be attributed to the kernel alone.
- **Fixed:** `STRATA_DETERMINISTIC=1` made all three sets of responses identical. The combined build was faster than the fixed controls, but this was a diagnostic comparison, not full release qualification against the deployed recipe.
- **Row grid alone:** at 250K the four-row scorer fell from 85.6 to 69.2 µs (best of five warmed measurements). Whole-reply time was 2.119 s versus 2.112 and 2.090 s. The synthetic INT8 benchmark does not measure K8V4 serving throughput.

## Cold prefill

`STRATA_SELECT_TWO_PASS=1` was checked separately from decode changes. At 128,008 and 250,008 uncached input tokens, 3,457,580 queries produced no selected-ID mismatches, rescoring differences or bound violations. With checking disabled, six cold 128K requests per arm yielded median first-token times of **35.993 / 35.221 / 35.967 s**. The challenger saved 0.746 s versus the faster control. It failed the overall gate on answer divergence and prose decode regression.

## Private evidence
The full receipts, traces and raw measurements remain private and are not published with this repository. They include the deployed configuration and qualification, CUDA patch and compiler inputs, Nsight traces, paired serving results, fixed-routing checks and cold-prefill measurements. Earlier context and parallel-agent reports also remain private.
