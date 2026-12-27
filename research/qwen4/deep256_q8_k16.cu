#include "deep256_q8_k16.hpp"
#include <cuda_runtime.h>

namespace {
__device__ __forceinline__ unsigned word4(const int8_t* p) {
    unsigned word;
    asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(__cvta_generic_to_global(p)));
    return word;
}
}
extern "C" __global__ void deep256_q8_k16(const int8_t* __restrict__ qs,
        const __half* __restrict__ d, const uint8_t* __restrict__ x,
        float* __restrict__ y, int n_out) {
    using namespace q8k16;
    // The ABI requires one complete warp; reject accidental launch geometry.
    if (blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1) return;
    const int lane = threadIdx.x, row0 = int(blockIdx.x) * ROWS;
    const int rowa = row0 + a_row(lane, 0), rowb = row0 + a_row(lane, 1);
    const int col = b_col(lane);
    Tree t0{}, t1{}, t2{}, t3{};
    // Each MMA result stays with its owning lane. Fold five pending left
    // subtrees per result instead of transposing 96 x 32 partials through shared.
#pragma unroll 1
    for (int rank = 0; rank < LANES; ++rank) {
        float total[4] = {};
#pragma unroll
        for (int i = 0; i < CHUNKS / LANES; ++i) {
            const int chunk = leaf(rank) + LANES * i;
            const int k = chunk * 16 + a_k(lane, 0);
            unsigned a0 = rowa < n_out ? word4(qs + size_t(rowa) * K + k) : 0;
            unsigned a1 = rowb < n_out ? word4(qs + size_t(rowb) * K + k) : 0;
            unsigned b = col < COLS ? word4(reinterpret_cast<const int8_t*>(x +
                    (size_t(col) * BLOCKS + chunk / 2) * 36 + 4 + (chunk % 2) * 16 + b_k(lane, 0))) : 0;
            int vals[4];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                         : "=r"(vals[0]), "=r"(vals[1]), "=r"(vals[2]), "=r"(vals[3])
                         : "r"(a0), "r"(a1), "r"(b), "r"(0));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = row0 + d_row(lane, r), c = d_col(lane, r);
                if (row < n_out && c < COLS) {
                    const uint8_t* block = x + (size_t(c) * BLOCKS + chunk / 2) * 36;
                    unsigned bits = unsigned(block[0]) | (unsigned(block[1]) << 8);
                    float scale = __fmul_rn(__half2float(d[size_t(row) * BLOCKS + chunk / 2]),
                                            __half2float(__ushort_as_half(bits)));
                    total[r] = __fmaf_rn(scale, float(vals[r]), total[r]);
                }
            }
        }
        const float result[4] = {t0.fold(rank, total[0]), t1.fold(rank, total[1]),
                                 t2.fold(rank, total[2]), t3.fold(rank, total[3])};
        if (rank == LANES - 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = row0 + d_row(lane, r), c = d_col(lane, r);
                if (row < n_out && c < COLS) y[size_t(c) * n_out + row] = result[r];
            }
        }
    }
}
