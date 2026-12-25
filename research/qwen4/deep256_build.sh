#!/usr/bin/env bash
# stage: export and patch only. build: also compile. parity: direct child of the lease holder only.
# early and warp are independent experiments, never stacked. Only request them after profiling split.
set -euo pipefail
umask 077
export LC_ALL=C
fail() { echo "deep256: $*" >&2; exit 1; }
usage='deep256_build.sh {stage|build|parity} RUN [base|early|warp]'
(( $# == 2 || $# == 3 )) || fail "$usage"
mode=$1 RUN=$2 variant=${3:-base}
case $mode in stage|build|parity) ;; *) fail "$usage";; esac
case $variant in base) suffix=;; early|warp) suffix=-$variant;; *) fail "$usage";; esac
: "${INFER_DATA_DIR:?Set INFER_DATA_DIR to the canonical shared coordinator data root}"
export INFER_DATA_DIR
S=$INFER_DATA_DIR/qwen4-trial/strata
CUDA=$HOME/app/deps/usr/local/cuda-12.8
script=$(realpath -e "$0")
R=${script%/*}
[[ ${RUN%/*} == "$INFER_DATA_DIR/qwen4-trial/optimization" &&
   ${RUN##*/} =~ ^deep256-[0-9]{8}T[0-9]{6}Z$ &&
   $RUN == "$(realpath -e "$RUN")" && -d $RUN && -O $RUN && $(stat -c %a "$RUN") == 700 ]] || fail 'not a private run directory'
src=$RUN/src$suffix B=$RUN/build$suffix
pin=3c7556d8b940b6547927767161afed78926ca7e6
help=$S/build/helpfix/help-format.patch
compat=$S/build/nvcc12-gcc15-compat.hpp
export PATH=$S/build/tools/bin:$CUDA/bin:/usr/bin:/bin PYTHONPATH=$S/build/tools PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH=$CUDA/lib64
unset CFLAGS CXXFLAGS CUDAFLAGS LDFLAGS CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export CC=/usr/bin/gcc CXX=/usr/bin/g++
space() {
    local free need
    free=$(df -B1 --output=avail "$RUN" | tail -1)
    need=$(((16 + $1) * 1024**3))
    printf 'step=%s free_bytes=%d required_bytes=%d\n' "$2" "$free" "$need" >&2
    (( free >= need )) || fail "$2 short by $((need - free)) bytes"
}

# Capture the same public dispatch used by the bench and reject silent fallbacks. At this pin only
# split has the histogram clear and 6 x (ceil(max_blocks/2048), nq) kernels; sample has 2 kernels.
coverage() {
    cat <<'PATCH'
diff --git a/engine/src/kernels/deep256_graph.hpp b/engine/src/kernels/deep256_graph.hpp
new file mode 100644
--- /dev/null
+++ b/engine/src/kernels/deep256_graph.hpp
@@ -0,0 +1 @@
+#pragma once
+#include <cuda_runtime.h>
+#include <cstdio>
+#include <cstdlib>
+#include <vector>
+
+namespace deep256 {
+inline void check(cudaError_t status) {
+    if (status != cudaSuccess) {
+        std::fprintf(stderr, "topk graph: %s\n", cudaGetErrorString(status));
+        std::exit(2);
+    }
+}
+template<class Launch>
+cudaGraphExec_t capture(Launch launch, unsigned nq, unsigned stride, bool split, bool sample) {
+    cudaStream_t stream;
+    cudaGraph_t graph;
+    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
+    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
+    launch(stream);
+    check(cudaStreamEndCapture(stream, &graph));
+    check(cudaStreamDestroy(stream));
+    size_t count = 0;
+    check(cudaGraphGetNodes(graph, nullptr, &count));
+    std::vector<cudaGraphNode_t> nodes(count);
+    check(cudaGraphGetNodes(graph, nodes.data(), &count));
+    int kernels = 0, clears = 0;
+    for (auto node : nodes) {
+        cudaGraphNodeType type;
+        check(cudaGraphNodeGetType(node, &type));
+        if (type == cudaGraphNodeTypeMemset) ++clears;
+        if (type != cudaGraphNodeTypeKernel) continue;
+        cudaKernelNodeParams p{};
+        check(cudaGraphKernelNodeGetParams(node, &p));
+        if (split && (p.gridDim.x != (stride + 2047) / 2048 || p.gridDim.y != nq || p.blockDim.x != 256)) {
+            std::fprintf(stderr, "wrong split topology\n");
+            std::exit(1);
+        }
+        ++kernels;
+    }
+    std::printf("dispatch rows=%u split=%d sample=%d kernels=%d clears=%d\n", nq, split, sample, kernels, clears);
+    if (kernels != (split ? 6 : sample ? 2 : 1) || clears != int(split)) {
+        std::fprintf(stderr, "topk dispatch mismatch\n");
+        std::exit(1);
+    }
+    cudaGraphExec_t exec;
+    check(cudaGraphInstantiate(&exec, graph, 0ULL));
+    check(cudaGraphDestroy(graph));
+    return exec;
+}
+inline bool enabled(const char* var) {
+    const char* v = std::getenv(var);
+    return v && std::atoi(v) == 1;
+}
+}  // namespace deep256
diff --git a/engine/src/kernels/qsa_topk_parity.cpp b/engine/src/kernels/qsa_topk_parity.cpp
--- a/engine/src/kernels/qsa_topk_parity.cpp
+++ b/engine/src/kernels/qsa_topk_parity.cpp
@@ -12 +12 @@
 #include "strata/kernels/qsa.hpp"
 #include "strata/kernels/qsa_select.hpp"
+#include "deep256_graph.hpp"
 
 #include <cuda_runtime.h>
@@ -32 +32 @@
-bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted) {
+bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted, bool replay = false) {
     const k::QsaShapes s = k::qsa_real_shapes();
     const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
     std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
+    auto set_steps = [&](int64_t length) {
     for (int64_t i = 0; i < nq; ++i) {
         int32_t* st = steps.data() + i * k::kStepCount;
-        const int64_t pos = ctx - nq + i;
+        const int64_t pos = length - nq + i;
         st[k::kStepPos] = (int32_t) pos;
@@ -42 +42 @@
         st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
     }
+    };
+    set_steps(ctx);
     std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
     std::normal_distribution<float> nd(0.f, 1.f);
     std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
+    auto fill = [&] {
     for (int64_t i = 0; i < nq; ++i) {
         const int32_t* st = steps.data() + i * k::kStepCount;
@@ -54 +54 @@
             tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
     }
+    };
+    fill();
     int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
@@ -64 +64 @@
     std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
+    cudaGraphExec_t exec = nullptr;
     auto same = [&](const std::vector<float>& sc) -> int64_t {
         ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
         ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
-        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
+        ck(cudaMemset(ids_new, 0xfe, a.size() * 4), "memset");
         k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
-        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
+        if (exec) ck(cudaGraphLaunch(exec, nullptr), "replay");
+        else k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
         ck(cudaDeviceSynchronize(), "sync");
@@ -96 +96 @@
     cudaEventDestroy(e0); cudaEventDestroy(e1);
+    bool graph_ok = true;
+    if (replay) {
+        // Same buffers, same graph, one stream. Force stale long-call counters across the identity path.
+        exec = deep256::capture([&](cudaStream_t st) {
+            k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, st, active);
+        }, nq, max_blocks, deep256::enabled("STRATA_TOPK_SPLIT"), false);
+        for (int length : {262144, 1024, 250003, 8191, 253953, 8192, 131075, 2052, 262143, 8195, 250003}) {
+            set_steps(length);
+            fill();
+            ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "update");
+            const auto c = same(scores), t = same(tied), e = same(equal);
+            const bool pass = c == nq && t == nq && e == nq;
+            std::printf("graph replay rows=%lld length=%d %s\n", (long long)nq, length, pass ? "PASS" : "FAIL");
+            graph_ok &= pass;
+        }
+        ck(cudaGraphExecDestroy(exec), "graph destroy");
+    }
     cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
-    const bool ok = same_cont == nq && same_tied == nq && same_equal == nq;
+    const bool ok = graph_ok && same_cont == nq && same_tied == nq && same_equal == nq;
     std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
@@ -120 +120 @@
             ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
         }
+        for (int rows = 1; rows <= 4; ++rows) {
+            for (int chunks : {1, 2, 16, 31, 32}) {
+                for (int delta : {-1, 0, 1, 3}) {
+                    int length = chunks * 8192 + delta;
+                    if (length <= 262144) ok = run_case(length, rows, 3, 262144, false) && ok;
+                }
+            }
+            ok = run_case(250003, rows, 3, 262144, false, true) && ok;
+        }
         std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
diff --git a/engine/src/kernels/qsa_rows_bench.cpp b/engine/src/kernels/qsa_rows_bench.cpp
--- a/engine/src/kernels/qsa_rows_bench.cpp
+++ b/engine/src/kernels/qsa_rows_bench.cpp
@@ -25 +25 @@
 #include "strata/kernels/qsa_select.hpp"
 #include "strata/kernels/rope_scaling.hpp"
+#include "deep256_graph.hpp"
 
 #include <cuda_runtime.h>
@@ -92 +92 @@
-constexpr int NH = 24, HD = 256, NKV = 2, IQ = 4, ID = 128;
+constexpr int NH = strata::core::kCompiledGeometry.n_head, HD = 256, NKV = 2, IQ = 4, ID = 128;
 constexpr int MAXT = 4;
@@ -239 +239 @@
     Table t_scores, t_topk, t_attn, t_append, t_layer, t_dense;
     for (int T = 1; T <= MAXT; ++T) {
+        const auto exec = deep256::capture([&](cudaStream_t stream) {
+            k::qsa_block_topk(scores, steps, T, max_blocks, cap, s, ids, stream);
+        }, T, max_blocks, deep256::enabled("STRATA_TOPK_SPLIT"), false);
+        ck(cudaGraphLaunch(exec, st), "dispatch");
+        ck(cudaStreamSynchronize(st), "dispatch sync");
+        ck(cudaGraphExecDestroy(exec), "destroy");
         t_scores.us[T] = tm.us([&] { k::qsa_block_scores(pooled, dead, q_idx, steps, T, max_blocks, s, scores, st); }, iters);
diff --git a/engine/src/kernels/qsa_topk_active_parity.cpp b/engine/src/kernels/qsa_topk_active_parity.cpp
--- a/engine/src/kernels/qsa_topk_active_parity.cpp
+++ b/engine/src/kernels/qsa_topk_active_parity.cpp
@@ -3 +3 @@
 #include "strata/kernels/qsa.hpp"
 #include "strata/kernels/qsa_select.hpp"
+#include "deep256_graph.hpp"
 #include <cuda_runtime.h>
@@ -55 +55 @@
     k::qsa_block_topk(ds, dt, c.queries, stride, cap, s, db, nullptr, active);
     ck(cudaDeviceSynchronize());
+    if (c.ctx == 131072 && c.queries == 256 && c.mode == 0) {
+        const auto exec = deep256::capture([&](cudaStream_t stream) {
+            k::qsa_block_topk(ds, dt, c.queries, stride, cap, s, db, stream, active);
+        }, c.queries, stride, false, deep256::enabled("STRATA_TOPK_SAMPLE"));
+        ck(cudaGraphLaunch(exec, nullptr));
+        ck(cudaDeviceSynchronize());
+        ck(cudaGraphExecDestroy(exec));
+    }
     std::vector<int32_t> a((size_t)(c.queries * cap)), b(a.size());
PATCH
}

candidate() {
    case $variant in
    early) cat <<'PATCH'
--- a/engine/src/kernels/cuda/qsa_select.cu
+++ b/engine/src/kernels/cuda/qsa_select.cu
@@ -2598 +2598 @@
     if (n_kv <= width) return;
     const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
+    if (b0 >= nb) return;
     uint32_t prefix = 0;
@@ -2610 +2610 @@
     }
-    if (P == 4 || b0 >= nb) return;
+    if (P == 4) return;
     constexpr int shift = 24 - 8 * (P < 4 ? P : 0);
@@ -2639 +2639 @@
     if (n_kv <= width) return;
+    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
+    if (b0 >= nb) return;
     const int pa = g_sp_state[3][q][0], ab = g_sp_state[3][q][1];
@@ -2644 +2644 @@
     if (blockIdx.x == 0 && t == 0) { g_sp_state[4][q][0] = (int) thr; g_sp_state[4][q][1] = ab2; }
-    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
     const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
PATCH
    ;;
    warp) cat <<'PATCH'
--- a/engine/src/kernels/cuda/qsa_select.cu
+++ b/engine/src/kernels/cuda/qsa_select.cu
@@ -2688 +2688 @@
     const int eq_budget = (int) (width - g_sp_state[4][q][1]);
-    if (t == 0) {                                      // the cells the chunks before this one select / hold at thr
-        int sel = 0, eqb = 0;
-        for (int c = 0; c < (int) blockIdx.x; ++c) {
-            const int g2 = g_sp_cnt[q][c][0], e2 = g_sp_cnt[q][c][1];
-            const int take = eq_budget - eqb < 0 ? 0 : (eq_budget - eqb > e2 ? e2 : eq_budget - eqb);
-            sel += g2 + take;
-            eqb += e2;
+    if (warp == 0) {
+        int sum_gt = 0, sum_eq = 0;
+        for (int c = lane; c < (int) blockIdx.x; c += 32) {
+            sum_gt += g_sp_cnt[q][c][0];
+            sum_eq += g_sp_cnt[q][c][1];
+        }
+#pragma unroll
+        for (int off = 16; off > 0; off >>= 1) {
+            sum_gt += __shfl_down_sync(0xffffffffu, sum_gt, off);
+            sum_eq += __shfl_down_sync(0xffffffffu, sum_eq, off);
+        }
+        if (lane == 0) {
+            s_sel0 = sum_gt + min(max(eq_budget, 0), sum_eq);
+            s_eqb0 = sum_eq;
         }
-        s_sel0 = sel;
-        s_eqb0 = eqb;
     }
     const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
PATCH
    ;;
    esac
}

sources() {
    find . -type f ! -path './.deep256/files.sha256' -print0 | sort -z | xargs -0 sha256sum
}
stage() (
    space 1 source
    [[ $(git -C "$S/repo" rev-parse HEAD) == "$pin" ]] || fail 'fork revision changed'
    sha256sum --check --quiet <<EOF
2abd2bc0dc3d14ca2d0f98b3e7d718633b0b2cea9319f966c691d030e270b9f8  $help
037e2f6ea622c9cdbcf2de9f366cd418d541ffae628c3a4f3ca7fc237f44d9e9  $compat
EOF
    [[ ! -L $src ]] || fail 'symlinked source'
    if [[ -e $src ]]; then
        cd "$src"
        [[ $(< .deep256/version) == "$pin $variant" ]] || fail 'wrong source variant'
        coverage | cmp - .deep256/coverage.patch
        candidate | cmp - .deep256/kernel.patch
        sources | cmp - .deep256/files.sha256
        return
    fi
    tmp=$(mktemp -d "$RUN/.src-$variant.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    cd "$tmp"
    git -C "$S/repo" archive "$pin" | tar --no-same-owner -xf -
    mkdir .deep256
    printf '%s %s\n' "$pin" "$variant" > .deep256/version
    cp "$help" .deep256/help-format.patch
    patch --batch -p1 --fuzz=0 < .deep256/help-format.patch
    coverage > .deep256/coverage.patch
    candidate > .deep256/kernel.patch
    for p in .deep256/{coverage,kernel}.patch; do
        if [[ -s $p ]]; then git apply --recount --whitespace=error "$p"; fi
    done
    sources > .deep256/files.sha256
    mv -T --no-clobber "$tmp" "$src"
    [[ ! -e $tmp ]] || fail 'concurrent source stage'
    trap - EXIT
)

build() (
    space 4 build
    [[ ! -L $B ]] || fail 'symlinked build'
    mkdir -p "$B"
    cd "$B"
    export TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME=$B/cache HOME=$B/home
    export CUDA_CACHE_PATH=$B/cache/cuda CCACHE_DISABLE=1 PYTHONNOUSERSITE=1
    mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$HOME"
    if [[ -e outputs.sha256 ]]; then
        sha256sum --check --quiet outputs.sha256 inputs.sha256
        return
    fi
    sha256sum "$script" "$R/deep256_probe.cu" "$src/.deep256/"* "$compat" "$CUDA/bin/"{nvcc,ptxas,nvdisasm} \
        "$S/build/tools/bin/"{cmake,ninja} /usr/bin/{gcc,g++} > inputs.sha256
    local flags=(--allow-unsupported-compiler -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -Xcompiler=-include "-Xcompiler=$compat")
    cmake -S "$src/engine" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite \
        -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
        -DCMAKE_CUDA_FLAGS="${flags[*]}" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build "$B" -j 2 --target strata qsa_topk_parity qsa_topk_active_parity qsa_two_pass_parity qsa_rows_bench
    nvcc "${flags[@]}" -arch=sm_86 -O3 "$R/deep256_probe.cu" -lcublas -o deep256_probe
    # Replay the actual qsa_select compile command, changing only output kind and diagnostics.
    python3 -B - <<'PY'
import json, pathlib, shlex, subprocess
row, = [r for r in json.loads(pathlib.Path('compile_commands.json').read_text()) if r['file'].endswith('/qsa_select.cu')]
args = shlex.split(row['command'])
args[args.index('-o') + 1] = 'qsa_select.cubin'
args[args.index('-c')] = '--cubin'
args = [x for x in args if not x.startswith(('--generate-code=', '-gencode='))]
args.extend(['-arch=sm_86', '-Xptxas=-v'])
with open('ptxas.log', 'w') as f:
    print(shlex.join(args), file=f, flush=True)
    subprocess.run(args, check=True, stdout=f, stderr=subprocess.STDOUT)
PY
    nvdisasm qsa_select.cubin > qsa_select.sass
    sha256sum --check --quiet inputs.sha256
    sha256sum strata deep256_probe qsa_topk_parity qsa_topk_active_parity qsa_two_pass_parity qsa_rows_bench \
        inputs.sha256 CMakeCache.txt compile_commands.json qsa_select.cubin ptxas.log qsa_select.sass > outputs.sha256.partial
    space 0 built
    mv -T outputs.sha256.partial outputs.sha256
)

if [[ $mode != parity ]]; then
    stage
    if [[ $mode == build ]]; then build; fi
    exit 0
fi

[[ ! -L $B ]] || fail 'symlinked build'
cd "$B"
sha256sum --check --quiet outputs.sha256 inputs.sha256
space 1 parity
# Exec, not a grandchild: the parent PID must be the exclusive campaign and switch lease holder.
exec python3 -I -B - "$RUN" "$variant" <<'PY'
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
run, variant = sys.argv[1:]
owner = os.getppid()
root = Path(os.environ['INFER_DATA_DIR'])
manager = subprocess.check_output(['systemctl', '--user', 'show-environment'], text=True, timeout=10)
roots = [line.partition('=')[2] for line in manager.splitlines() if line.startswith('INFER_DATA_DIR=')]
if (not root.is_absolute() or len(roots) != 1 or not roots[0] or
        not Path(roots[0]).is_absolute() or root.resolve(strict=True) != Path(roots[0]).resolve(strict=True)):
    sys.exit('INFER_DATA_DIR does not match the user manager GPU lock root')
locks = [root / 'inference-skill-20261117/.next128-gpu-campaign.lock',
         Path.home() / 'app/infer-server/.engine-state.switch.lock']
def observe(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()

def released():
    rows = Path('/proc/locks').read_text().splitlines()
    for path in locks:
        st = path.lstat()
        key = f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}'
        if os.getppid() != owner or not any(r.split()[1:] == ['FLOCK', 'ADVISORY', 'WRITE', str(owner), key, '0', 'EOF'] for r in rows):
            sys.exit('missing exclusive coordinator lease: ' + path.name)
    if observe('ss', '-Hlt', 'sport = :8080 or sport = :18080'):
        sys.exit('backend listener during parity')
    if observe('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'):
        sys.exit('GPU not released')
    if int(re.search(r'^MemAvailable:\s+(\d+) kB', Path('/proc/meminfo').read_text(), re.M)[1]) < 52 * 1024**2:
        sys.exit('insufficient available host memory')
    return observe('nvidia-smi', '--query-gpu=timestamp,uuid,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.free', '--format=csv,noheader,nounits')

released()
out = Path(tempfile.mkdtemp(prefix='cuda-' + variant + '-', dir=run))
print(out, file=sys.stderr, flush=True)
env = {'PATH':'/usr/bin:/bin', 'LC_ALL':'C', 'LD_LIBRARY_PATH':os.environ['LD_LIBRARY_PATH'],
       'CUDA_CACHE_PATH':str(out / 'cache'), 'TMPDIR':str(out)}
summary = dict(variant=variant, receipts=str(out), binary_sha256=Path('outputs.sha256').read_text().split()[0])

def invoke(name, exe, *args, **flags):
    argv = [str(Path.cwd() / exe), *args]
    before = released()
    started = time.monotonic_ns()
    with (out / (name + '.log')).open('x') as log, (out / (name + '.err')).open('x') as err:
        result = subprocess.run(argv, env=env | flags, stdin=subprocess.DEVNULL, stdout=log, stderr=err, timeout=120)
    elapsed = time.monotonic_ns() - started
    record = dict(name=name, argv=argv, flags=flags, rc=result.returncode, ns=elapsed, before=before, after=released())
    with (out / 'runs.jsonl').open('a') as f:
        print(json.dumps(record), file=f)
    if result.returncode != 0:
        return None  # including 77 (skip)
    return (out / (name + '.log')).read_text()

probe = invoke('probe', 'deep256_probe')
summary['probe'] = json.loads(probe) if probe else None
split = invoke('split', 'qsa_topk_parity', '--selftest', STRATA_TOPK_SPLIT='1')
summary['split'] = bool(split and split.count('split=1 sample=0 kernels=6 clears=1') == 4 and
                        split.count('graph replay rows=') == 44 and 'qsa_topk_parity: PASS' in split and
                        invoke('tail', 'qsa_topk_parity', '250003', '4', '3', '262144', '0', STRATA_TOPK_SPLIT='1'))
for sample in (0, 1):
    name = 'sample' if sample else 'active'
    active = invoke(name, 'qsa_topk_active_parity', STRATA_TOPK_ACTIVE_ANY='1', STRATA_TOPK_SAMPLE=str(sample))
    summary[name] = bool(active and f'sample={sample} kernels={1+sample}' in active and 'PASS:' in active)
two = invoke('two-pass', 'qsa_two_pass_parity', STRATA_SELECT_TWO_PASS='1')
summary['two_pass'] = bool(two and 'PASS: two-pass ids identical' in two)

def timings():
    minima = {}
    for ctx in (32768, 131072, 250000):
        by_split = {0:{}, 1:{}}
        for rep in range(5):
            for flag in (rep % 2, 1 - rep % 2):
                raw = invoke(f'rows-{ctx}-{rep}-{flag}', 'qsa_rows_bench', '--ctx', str(ctx), '--max-context',
                             '262144', '--iters', '10', '--no-dense', STRATA_QSA_ROWS='1', STRATA_TOPK_SPLIT=str(flag))
                if not raw or raw.count(f'split={flag} sample=0 kernels={1+5*flag} clears={flag}') != 4:
                    return None
                found = re.findall(r'^  (scores|topk|attn|append|layer)\s+.*?\s(T=1 .*?)\s+\|', raw, re.M)
                if len(found) != 5 or len(dict(found)) != 5:
                    return None
                for stage, line in found:
                    values = re.findall(r'T=(\d)\s+([\d.]+)', line)
                    if [t for t, _ in values] != list('1234'):
                        return None
                    times = [float(v) for _,v in values]
                    old = by_split[flag].get(stage, times)
                    by_split[flag][stage] = list(map(min, old, times))
        wide, split = by_split[0], by_split[1]
        minima[ctx] = {'wide_us':wide, 'split_us':split,
                       'layer_speedup': [a / b for a,b in zip(wide['layer'], split['layer'])],
                       'wide_topk_share': [a / b for a,b in zip(wide['topk'], wide['layer'])]}
    return minima

summary['rows'] = timings() if summary['split'] else None
summary['ok'] = all(summary[k] for k in ('probe','split','active','sample','two_pass','rows'))
line = json.dumps(summary, allow_nan=False, separators=(',',':'))
(out / 'summary.json').write_text(line + '\n')
print(line)
sys.exit(0 if summary['ok'] else 1)
PY
