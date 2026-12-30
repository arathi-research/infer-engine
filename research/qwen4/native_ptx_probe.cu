// Compilation study only. The portable executable has no CUDA dependency;
// the CUDA translation unit has no launcher or device runtime entry point.
#ifndef NATIVE_PTX_HOST_ONLY
#include "deep256_q8_stream.cu"  // #87 control: deep256_q8_cta256, unchanged.
#endif
#include "native_ptx_oracle.hpp"

#ifdef NATIVE_PTX_HOST_ONLY
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    try {
        native_ptx::need(argc == 2 && std::string_view(argv[1]) == "--host",
                         "usage: native_ptx_probe --host");
        native_ptx::run_host(std::cout);
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "native PTX probe: " << e.what() << '\n';
        return 1;
    }
}
#else
namespace {
using native_ptx::ScalePair;
constexpr int THREADS = native_ptx::THREADS, ROWS = THREADS / WARP;
static_assert(K == q8scale::K && T == q8scale::T && N_BLOCKS == q8scale::BLOCKS);
static_assert(X_PITCH == q8scale::X_BLOCK && ROWS == native_ptx::ROWS);
static_assert(T * K + native_ptx::PAIRS * sizeof(ScalePair) == native_ptx::SHARED_BYTES);
static_assert(alignof(int4) >= alignof(ScalePair) && T * K % alignof(ScalePair) == 0);

__device__ __forceinline__ void stage_pairs(const uint8_t* x, int tid, int4* quant, ScalePair* scale) {
    // Same 4-byte sectors, groups and waits as #87 stage_x<256>. Its scalar
    // store is inside that helper, so it cannot be called for the paired layout.
    constexpr int SECTOR = 4, LANES_PER_RECORD = BLOCK_BYTES / SECTOR;
    constexpr int RECORDS_PER_PASS = THREADS / LANES_PER_RECORD;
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
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    // Six full warps, one aligned pair per thread. The two Q8_1 records
    // are 64 records apart; take only their low binary16 d, never the sum.
    if (tid < native_ptx::PAIRS) {
        ScalePair pair;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = native_ptx::record(tid, h);
            pair.v[h] = __half2float(*reinterpret_cast<const __half*>(x + r * X_PITCH));
        }
        scale[tid] = pair;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ ScalePair load_pair(const ScalePair* p) {
    const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    ScalePair pair;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];"
                 : "=f"(pair.v[0]), "=f"(pair.v[1]) : "r"(addr) : "memory");
    return pair;
}
} // namespace

// Exact #87 packed ABI: T6 K2048 N512/8192, min(N/8,492) CTAs, 256 threads,
// 13824 dynamic shared bytes. Only the FP32 scale staging and loads differ.
extern "C" __global__ __launch_bounds__(256) void native_ptx_q8_cta256(
        const int8_t* __restrict__ qs, const __half* __restrict__ d,
        const uint8_t* __restrict__ x, float* __restrict__ y, int n) {
    extern __shared__ int4 shared[];
    constexpr int CHUNKS = K / sizeof(int4);
    const int tid = int(threadIdx.x), lane = tid % WARP;
    auto* const scale = reinterpret_cast<ScalePair*>(shared + T * CHUNKS);
    stage_pairs(x, tid, shared, scale);

    for (int group = int(blockIdx.x); group < n / ROWS; group += int(gridDim.x)) {
        const int row = group * ROWS + tid / WARP;
        const auto* w = reinterpret_cast<const int4*>(qs + row * K);
        const auto* wd = d + row * N_BLOCKS;
        float acc[T] = {};
#pragma unroll 1
        for (int pass = 0; pass < CHUNKS / WARP; ++pass) {
            const int c = lane + pass * WARP;
            const int4 wv = __ldg(w + c);
            const int b = c / 2;
            const float dw = __half2float(wd[b]);
#pragma unroll
            for (int plane = 0; plane < T / 2; ++plane) {
                const ScalePair pair = load_pair(scale + native_ptx::slot_for(plane, b));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * plane + h;
                    const int4 xv = shared[j * CHUNKS + c];
                    int dot = __dp4a(wv.x, xv.x, 0);
                    dot = __dp4a(wv.y, xv.y, dot);
                    dot = __dp4a(wv.z, xv.z, dot);
                    dot = __dp4a(wv.w, xv.w, dot);
                    const float ds = __fmul_rn(dw, pair.v[h]);
                    acc[j] = __fmaf_rn(ds, float(dot), acc[j]);
                }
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
#endif
