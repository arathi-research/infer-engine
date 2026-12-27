#include "deep256_q8_split.hpp"
#include <cuda_runtime.h>

namespace {
__device__ __forceinline__ unsigned word4(const int8_t* p) {
    unsigned v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_global(p)));
    return v;
}
}
extern "C" __global__ void deep256_q8_partial(const int8_t* __restrict__ qs,
        const __half* __restrict__ d, const uint8_t* __restrict__ x,
        float* __restrict__ scratch, int n_out) {
    using namespace q8k16;
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 4 || gridDim.z != 1) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row0 = int(blockIdx.x) * ROWS, split = int(blockIdx.y);
    const int rowa = row0 + a_row(lane, 0), rowb = row0 + a_row(lane, 1);
    const int col = b_col(lane);
    __shared__ float subtree[4][32][4];
    float pair[4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int rank = q8split::rank(split, warp, j);
        float total[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = leaf(rank) + LANES * i;
            const int k = chunk * 16 + a_k(lane, 0);
            unsigned a0 = rowa < n_out ? word4(qs + size_t(rowa) * K + k) : 0;
            unsigned a1 = rowb < n_out ? word4(qs + size_t(rowb) * K + k) : 0;
            unsigned b = col < COLS ? word4(reinterpret_cast<const int8_t*>(x +
                q8split::x_quant(col, chunk) + b_k(lane, 0))) : 0;
            int v[4];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                : "r"(a0), "r"(a1), "r"(b), "r"(0));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = row0 + d_row(lane, r), c = d_col(lane, r);
                if (row < n_out && c < COLS) {
                    const uint8_t* block = x + q8split::x_block(c, chunk);
                    unsigned bits = unsigned(block[0]) | (unsigned(block[1]) << 8);
                    float scale = __fmul_rn(__half2float(d[size_t(row) * BLOCKS + chunk / 2]),
                                             __half2float(__ushort_as_half(bits)));
                    total[r] = __fmaf_rn(scale, float(v[r]), total[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            pair[r] = j == 0 ? total[r] : __fadd_rn(pair[r], total[r]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) subtree[warp][lane][r] = pair[r];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + d_row(lane, r), c = d_col(lane, r);
            if (row < n_out && c < COLS) {
                scratch[q8split::index(split, c, row, n_out)] = q8split::fold4(
                    subtree[0][lane][r], subtree[1][lane][r], subtree[2][lane][r], subtree[3][lane][r]);
            }
        }
    }
}
extern "C" __global__ void deep256_q8_join(const float* __restrict__ scratch,
        float* __restrict__ y, int n_out) {
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.y != 1 || gridDim.z != 1) return;
    size_t i = size_t(blockIdx.x) * 128 + threadIdx.x;
    size_t n = size_t(q8k16::COLS) * n_out;
    if (i < n) {
        y[i] = q8split::fold4(scratch[i], scratch[n + i], scratch[2*n + i], scratch[3*n + i]);
    }
}
