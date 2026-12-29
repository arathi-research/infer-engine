#include "deep256_q8_stream.cu"

#include <cstddef>

namespace {
constexpr int N = 512, THREADS = 256, ROWS = THREADS / WARP, GROUPS = N / ROWS;
constexpr int SHARED_BYTES = T * K + X_RECORDS * sizeof(float);
static_assert(GROUPS == 64 && N % ROWS == 0);

struct Buffer {
    const void* data;
    std::size_t bytes, alignment;
};

// Fixed packed layouts only. The caller owns these device allocation extents;
// do not query or dereference any device pointer on the host.
bool disjoint(const int8_t* q0, const __half* d0, const int8_t* q1, const __half* d1,
        const uint8_t* x, float* y0, float* y1) {
    constexpr std::size_t Q = N * K, D = N * N_BLOCKS * sizeof(__half), Y = T * N * sizeof(float);
    const Buffer buffers[] = {{q0, Q, 16}, {d0, D, 2}, {q1, Q, 16}, {d1, D, 2},
                              {x, X_RECORDS * X_PITCH, 4}, {y0, Y, 4}, {y1, Y, 4}};
    uintptr_t begin[7], end[7];
    for (unsigned i = 0; i < 7; ++i) {
        const auto [data, bytes, alignment] = buffers[i];
        begin[i] = reinterpret_cast<uintptr_t>(data);
        if (!begin[i] || begin[i] % alignment || begin[i] > UINTPTR_MAX - bytes) return false;
        end[i] = begin[i] + bytes;
        for (unsigned j = 0; j < i; ++j) {
            if (begin[i] < end[j] && begin[j] < end[i]) return false;
        }
    }
    return true;
}
} // namespace

extern "C" __global__ __launch_bounds__(THREADS) void deep256_q8_pair_cta256(
        const int8_t* __restrict__ q0, const __half* __restrict__ d0,
        const int8_t* __restrict__ q1, const __half* __restrict__ d1,
        const uint8_t* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1) {
    extern __shared__ int4 shared[];
    constexpr int CHUNKS = K / sizeof(int4);
    const int tid = int(threadIdx.x), lane = tid % WARP;
    float* const scale = reinterpret_cast<float*>(shared + T * CHUNKS);
    stage_x<THREADS>(x, tid, shared, scale);

    // Each CTA belongs to one projection. Both halves stage the complete X;
    // there is no cross-CTA sharing and y0/y1 are separate packed T-by-N planes.
    const int block = int(blockIdx.x);
    const bool up = block >= GROUPS;
    const int row = (block % GROUPS) * ROWS + tid / WARP;
    const auto* w = reinterpret_cast<const int4*>((up ? q1 : q0) + row * K);
    const auto* wd = (up ? d1 : d0) + row * N_BLOCKS;
    float acc[T] = {};
#pragma unroll 1
    for (int pass = 0; pass < CHUNKS / WARP; ++pass) {
        const int c = lane + pass * WARP;
        const int4 wv = __ldg(w + c);
        const int b = c / 2;
        const float dw = __half2float(wd[b]);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const int4 xv = shared[j * CHUNKS + c];
            int dot = __dp4a(wv.x, xv.x, 0);
            dot = __dp4a(wv.y, xv.y, dot);
            dot = __dp4a(wv.z, xv.z, dot);
            dot = __dp4a(wv.w, xv.w, dot);
            const float ds = __fmul_rn(dw, scale[j * N_BLOCKS + b]);
            acc[j] = __fmaf_rn(ds, float(dot), acc[j]);
        }
    }
    float* const y = up ? y1 : y0;
#pragma unroll
    for (int j = 0; j < T; ++j) {
        float v = acc[j];
#pragma unroll
        for (int delta = WARP / 2; delta > 0; delta >>= 1) {
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, delta));
        }
        if (lane == 0) y[j * N + row] = v;
    }
}

// Compiled call sites, never invoked by the static study. A true return means
// the descriptor was accepted, not that a device execution succeeded.
extern "C" bool deep256_q8_pair_launch(const int8_t* q0, const __half* d0,
        const int8_t* q1, const __half* d1, const uint8_t* x, float* y0, float* y1, cudaStream_t stream) {
    if (!disjoint(q0, d0, q1, d1, x, y0, y1)) return false;
    deep256_q8_pair_cta256<<<2 * GROUPS, THREADS, SHARED_BYTES, stream>>>(q0, d0, q1, d1, x, y0, y1);
    return true;
}

extern "C" bool deep256_q8_pair_control(const int8_t* q0, const __half* d0,
        const int8_t* q1, const __half* d1, const uint8_t* x, float* y0, float* y1, cudaStream_t stream) {
    if (!disjoint(q0, d0, q1, d1, x, y0, y1)) return false;
    deep256_q8_cta256<<<GROUPS, THREADS, SHARED_BYTES, stream>>>(q0, d0, x, y0, N);
    deep256_q8_cta256<<<GROUPS, THREADS, SHARED_BYTES, stream>>>(q1, d1, x, y1, N);
    return true;
}
