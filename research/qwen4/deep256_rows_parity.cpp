// Standalone SM86 scorer check. Link only this object, the chosen qsa_select.cu.o and libcudart.
// qsa_rows_bench --rows can compare the row kernel with itself when STRATA_QSA_ROWS=1.
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
constexpr int rows = 4, dim = 128, query = 4 * dim, limit = 262144;
constexpr int stride = limit / 4 + 2, cap = 2051, guard = 64;
using Lengths = std::array<int, rows>;
const auto shape = k::qsa_real_shapes();

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "rows parity: %s\n", message);
        std::exit(1);
    }
}
void check(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }

template<class T> struct Device {
    T* p;
    explicit Device(size_t n = 1) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { check(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Result {
    float scores[guard + rows * stride + guard];
    int32_t ids[guard + rows * cap + guard];
};

template<class T>
void compare(const char* field, const T* expected, const T* got, int pitch, int t, const Lengths& n, bool replay) {
    const int size = 2 * guard + rows * pitch;
    if (!std::memcmp(expected, got, sizeof(T) * size)) return;
    for (int i = 0; i < size; ++i) {
        auto a = std::bit_cast<uint32_t>(expected[i]), b = std::bit_cast<uint32_t>(got[i]);
        if (a == b) continue;
        int offset = i - guard;
        std::fprintf(stderr, "FAIL %s T=%d n_kv=[%d,%d,%d,%d] %s offset=%d row=%d col=%d expected=%08x got=%08x\n",
                     replay ? "graph" : "direct", t, n[0], n[1], n[2], n[3], field, offset,
                     offset < 0 ? -1 : offset / pitch, offset % pitch, a, b);
        std::exit(1);
    }
}

// The reference is poisoned every call. Only defined prefixes may replace the previous
// candidate state: check untouched padding, inactive rows and both ends of each buffer.
void verify(const Result& ref, Result& expected, const Result& got, int t, const Lengths& n, bool replay) {
    for (int r = 0; r < t; ++r) {
        int ns = n[r] / 4 + 1, width = std::min(n[r], cap), tail = n[r] % 4;
        int sc = guard + r * stride, id = guard + r * cap;
        for (int i = 0; i < ns; ++i) {
            float v = ref.scores[sc + i];
            require(std::isfinite(v) && v >= 0 && (v >= 1e9f) == (tail && i == ns - 1), "invalid reference score");
        }
        for (int i = 0; i < width; ++i) {
            int v = ref.ids[id + i];
            require(v >= 0 && v < n[r] && (!i || v > ref.ids[id + i - 1]), "invalid reference ID");
            if (i >= width - tail) require(v == n[r] - width + i, "reference dropped partial tail");
        }
        std::copy_n(ref.scores + sc, ns, expected.scores + sc);
        std::copy_n(ref.ids + id, width, expected.ids + id);
    }
    compare("score", expected.scores, got.scores, stride, t, n, replay);
    compare("ID", expected.ids, got.ids, cap, t, n, replay);
}

template<class Launch> cudaGraphExec_t capture(cudaStream_t stream, int t, Launch launch) {
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    int multi = 0, other = 0;
    for (auto node : nodes) {
        cudaGraphNodeType kind;
        check(cudaGraphNodeGetType(node, &kind));
        if (kind != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(node, &params));
        const char* name = nullptr;
        check(cudaFuncGetName(&name, params.func));
        std::printf("dispatch T=%d kernel=%s grid=%ux%u threads=%u\n", t, name, params.gridDim.x,
                    params.gridDim.y, params.blockDim.x);
        if (std::strstr(name, "block_scores_multi_kernel")) ++multi;
        else if (!std::strstr(name, "topk")) ++other;
    }
    require(multi == 1 && other > 0, "expected one multi scorer and a distinct row scorer");
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0ULL));
    check(cudaGraphDestroy(graph));
    return exec;
}
} // namespace

int main() {
    // These are cached by the public dispatcher on first use. Call the candidate directly.
    require(!setenv("STRATA_QSA_ROWS", "0", 1) && !setenv("STRATA_SCORES_MULTI", "1", 1) &&
            !setenv("STRATA_SCORES_HALVE", "0", 1), "cannot select multi reference");
    require(shape.idx_dim == dim && shape.idx_n_head == 4 && shape.idx_block == 4 &&
            k::qsa_selection_width(limit, shape) == cap, "unexpected QSA geometry");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Device<float> pool(stride * dim), dead(dim), q(rows * query);
    Device<int32_t> steps(rows * k::kStepCount);
    Device<Result> a, b;
    auto ref = std::make_unique<Result>(), got = std::make_unique<Result>(), expected = std::make_unique<Result>();
    std::mt19937 rng(173);
    auto sample = [&] { return (int(rng() >> 8) - 8388608) * 0x1p-22f; };
    {
        std::vector<float> keys(stride * dim);
        for (auto& x : keys) x = 0.09f * sample();
        check(cudaMemcpy(pool.p, keys.data(), keys.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    // Verify contiguous windows as well as ragged batches with the longest row in every position.
    std::vector<Lengths> cases;
    for (int first : {262141, 1, 250001, 101, 2048, 2050, 30, 8191, 16383, 32767, 131071, 253951})
        cases.push_back({first, first + 1, first + 2, first + 3});
    for (Lengths n : {Lengths{262144, 2, 250003, 5}, Lengths{3, 262143, 4, 8192},
                      Lengths{262142, 2051, 131072, 2052}}) {
        for (int i = 0; i < rows; ++i) {
            cases.push_back(n);
            std::rotate(n.begin(), n.begin() + 1, n.end());
        }
    }
    for (int t = 1; t <= rows; ++t) {
        auto launch = [&] {
            k::qsa_block_scores(pool.p, dead.p, q.p, steps.p, t, stride, shape, a.p->scores + guard, stream);
            k::qsa_block_topk_ref(a.p->scores + guard, steps.p, t, stride, cap, shape, a.p->ids + guard, stream);
            require(k::qsa_block_scores_rows(pool.p, dead.p, q.p, steps.p, t, stride, shape,
                                             b.p->scores + guard, stream), "row scorer refused shape");
            k::qsa_block_topk(b.p->scores + guard, steps.p, t, stride, cap, shape, b.p->ids + guard, stream);
        };
        auto exec = capture(stream, t, launch);
        for (bool replay : {false, true}) {
            for (size_t c = 0; c < cases.size(); ++c) {
                const auto& n = cases[c];
                int32_t st[rows * k::kStepCount]{};
                float queries[rows * query]{}, spare[dim];
                for (auto& x : spare) x = sample();
                spare[0] = 128; // distinguish a dead-key substitution even after the +1e9 rounding
                for (int r = 0; r < t; ++r) {
                    auto* step = st + r * k::kStepCount;
                    step[k::kStepPos] = n[r] - 1;
                    step[k::kStepNKv] = n[r];
                    step[k::kStepNBid] = n[r] / 4;
                    step[k::kStepWidth] = k::qsa_selection_width(n[r], shape);
                    // All-equal complete blocks interleaved with independent signed queries.
                    if ((c + r) % 7 == 2) continue;
                    float* row = queries + r * query;
                    for (int i = 0; i < query; ++i) row[i] = sample();
                    row[0] = 1.0f + r;
                }
                check(cudaMemcpyAsync(steps.p, st, sizeof(st), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(q.p, queries, sizeof(queries), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(dead.p, spare, sizeof(spare), cudaMemcpyHostToDevice, stream));
                check(cudaMemsetAsync(a.p, 0xff, sizeof(Result), stream));
                if (!replay || c == 0) {
                    std::memset(expected.get(), 0xa5, sizeof(Result));
                    check(cudaMemsetAsync(b.p, 0xa5, sizeof(Result), stream));
                }
                if (replay) check(cudaGraphLaunch(exec, stream));
                else launch();
                check(cudaMemcpyAsync(ref.get(), a.p, sizeof(Result), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(got.get(), b.p, sizeof(Result), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                verify(*ref, *expected, *got, t, n, replay);
            }
        }
        check(cudaGraphExecDestroy(exec));
        std::printf("PASS T=%d stride=%d direct=%zu replay=%zu scores+ids+guards\n", t, stride, cases.size(), cases.size());
    }
    check(cudaStreamDestroy(stream));
}
