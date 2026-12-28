#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int K = 2048, T = 6, WARP = 32;
constexpr int BLOCK_BYTES = 32, X_HEADER = 4, X_PITCH = X_HEADER + BLOCK_BYTES;
constexpr int N_BLOCKS = K / BLOCK_BYTES, X_RECORDS = T * N_BLOCKS;
constexpr int RECORDS_PER_GROUP = 128;
static_assert(sizeof(int4) == 16 && sizeof(__half) == 2);
static_assert(X_RECORDS % RECORDS_PER_GROUP == 0);
static_assert(T * K + X_RECORDS * sizeof(float) == 13824);

// One octet copies one Q8_1 record's quant payload. Each lane needs only
// 4-byte alignment, and each warp writes 128 contiguous shared bytes.
template<int Threads>
__device__ __forceinline__ void stage_x(const uint8_t* x, int tid, int4* quant, float* scale) {
    constexpr int SECTOR = 4, LANES_PER_RECORD = BLOCK_BYTES / SECTOR;
    constexpr int RECORDS_PER_PASS = Threads / LANES_PER_RECORD;
    static_assert(RECORDS_PER_GROUP % RECORDS_PER_PASS == 0);
    const int record = tid / LANES_PER_RECORD;
    const int offset = (tid % LANES_PER_RECORD) * SECTOR;
    const auto src = __cvta_generic_to_global(x + record * X_PITCH + X_HEADER + offset);
    const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(quant)) + record * BLOCK_BYTES + offset;
#pragma unroll
    for (int group = 0; group < X_RECORDS; group += RECORDS_PER_GROUP) {
#pragma unroll
        for (int i = 0; i < RECORDS_PER_GROUP; i += RECORDS_PER_PASS) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                         :: "r"(dst + (group + i) * BLOCK_BYTES), "l"(src + (group + i) * X_PITCH)
                         : "memory");
        }
        // Uniform commits: 8 copies per lane at 128 threads, 4 at 256.
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    // Convert only the low half of ds while the quant transfers are in flight.
#pragma unroll
    for (int base = 0; base < X_RECORDS; base += Threads) {
        const int b = base + tid;
        if (base + Threads <= X_RECORDS || b < X_RECORDS) {
            scale[b] = __half2float(*reinterpret_cast<const __half*>(x + b * X_PITCH));
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();  // Each lane waits for its own copies; now all lanes may read them.
}

// SM86 benchmark contract only: N is 512 or 8192; qs is 16-byte aligned, x
// is 4-byte aligned, and d and y are naturally aligned. The caller launches
// (Threads, 1, 1), grid (min(N / (Threads / 32), 492), 1, 1), 13824 shared bytes.
template<int Threads>
__device__ __forceinline__ void stream_q8(const int8_t* __restrict__ qs,
        const __half* __restrict__ d, const uint8_t* __restrict__ x,
        float* __restrict__ y, int n, int4* shared) {
    constexpr int ROWS = Threads / WARP, CHUNKS = K / sizeof(int4);
    constexpr int QUANT_VECS = T * CHUNKS;
    const int tid = int(threadIdx.x), lane = tid % WARP;
    float* const scale = reinterpret_cast<float*>(shared + QUANT_VECS);
    stage_x<Threads>(x, tid, shared, scale);

    // Both widths are exact multiples of ROWS. Keep the loop exit uniform
    // across the CTA so ptxas need not emit a divergent shuffle slow path.
    for (int group = int(blockIdx.x); group < n / ROWS; group += int(gridDim.x)) {
        const int row = group * ROWS + tid / WARP;
        const auto* w = reinterpret_cast<const int4*>(qs + row * K);
        const auto* wd = d + row * N_BLOCKS;
        float acc[T] = {};
        // Keep one K pass's operands live; the six columns reuse its weight load.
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
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float v = acc[j];
#pragma unroll
            for (int delta = WARP / 2; delta > 0; delta >>= 1) {
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, delta));
            }
            if (lane == 0) y[j * n + row] = v;
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void deep256_q8_cta128(const int8_t* qs,
        const __half* d, const uint8_t* x, float* y, int n) {
    extern __shared__ int4 shared[];
    stream_q8<128>(qs, d, x, y, n, shared);
}

extern "C" __global__ __launch_bounds__(256) void deep256_q8_cta256(const int8_t* qs,
        const __half* d, const uint8_t* x, float* y, int n) {
    extern __shared__ int4 shared[];
    stream_q8<256>(qs, d, x, y, n, shared);
}
