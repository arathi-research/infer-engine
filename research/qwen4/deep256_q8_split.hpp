#pragma once
#include "deep256_q8_k16.hpp"
#include <cstddef>

#ifdef __CUDACC__
#define SPLIT_HD __host__ __device__
#else
#define SPLIT_HD
#endif
namespace q8split {
SPLIT_HD constexpr int rank(int split, int warp, int j) { return split * 8 + warp * 2 + j; }
SPLIT_HD constexpr int x_block(int c, int chunk) { return (c * q8k16::BLOCKS + chunk / 2) * 36; }
SPLIT_HD constexpr int x_quant(int c, int chunk) { return x_block(c, chunk) + 4 + (chunk % 2) * 16; }
SPLIT_HD constexpr size_t index(int split, int c, int row, int n) {
    return (size_t(split) * q8k16::COLS + c) * n + row;
}
SPLIT_HD inline float fold4(float a, float b, float c, float d) {
    using Tree = q8k16::Tree;
    return Tree::add(Tree::add(a, b), Tree::add(c, d));
}
}
#undef SPLIT_HD

// Producer: grid (ceil(n_out/16), 4, 1), block (128,1,1).
// Join: grid (ceil(6*n_out/128),1,1), block (128,1,1).
// qs, d, x have the #62 K16 layout and alignment. scratch has 4*6*n_out
// floats in [split][column][row] order; y has 6*n_out floats in
// [column][row] order. All buffers are disjoint. n_out must be positive.
#ifdef __CUDACC__
#include <cuda_fp16.h>
extern "C" __global__ void deep256_q8_partial(const int8_t* qs, const __half* d,
    const uint8_t* x, float* scratch, int n_out);
extern "C" __global__ void deep256_q8_join(const float* scratch, float* y, int n_out);
#endif
