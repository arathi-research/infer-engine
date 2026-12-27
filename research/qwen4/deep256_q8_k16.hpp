#pragma once
#include <cstdint>

// PTX mma m16n8k16 row.col: four consecutive bytes per fragment register.
#ifdef __CUDACC__
#define Q8_HD __host__ __device__
#else
#define Q8_HD
#endif
namespace q8k16 {
constexpr int K = 2048, ROWS = 16, COLS = 6, PAD_COLS = 8, CHUNKS = 128;
constexpr int BLOCKS = 64, LANES = 32;
Q8_HD constexpr int a_row(int lane, int reg) { return lane / 4 + 8 * reg; }
Q8_HD constexpr int a_k(int lane, int byte) { return (lane % 4) * 4 + byte; }
Q8_HD constexpr int b_col(int lane) { return lane / 4; }
Q8_HD constexpr int b_k(int lane, int byte) { return (lane % 4) * 4 + byte; }
Q8_HD constexpr int d_row(int lane, int reg) { return lane / 4 + 8 * (reg / 2); }
Q8_HD constexpr int d_col(int lane, int reg) { return 2 * (lane % 4) + reg % 2; }
// Visit the leaves of stock lane zero's XOR tree in depth-first order.
// Example: (0+16) + (8+24), then (4+20) + (12+28), and so on.
Q8_HD inline int leaf(int rank) {
#ifdef __CUDA_ARCH__
    return int(__brev(unsigned(rank)) >> 27);
#else
    return (rank % 2)*16 + ((rank >> 1) & 1)*8 + (rank & 4) + ((rank >> 3) & 1)*2 + (rank >> 4);
#endif
}
struct Tree {
    // An indexed array with a variable exit materializes in device local
    // memory. Each field holds a completed left subtree of the named size.
    float one, two, four, eight, sixteen;
    Q8_HD static inline float add(float left, float right) {
#ifdef __CUDA_ARCH__
        return __fadd_rn(left, right);
#else
        return left + right;
#endif
    }
    Q8_HD inline float fold(int rank, float v) {
        if (!(rank & 1))  { one = v; return 0.f; }
        v = add(one, v);
        if (!(rank & 2))  { two = v; return 0.f; }
        v = add(two, v);
        if (!(rank & 4))  { four = v; return 0.f; }
        v = add(four, v);
        if (!(rank & 8))  { eight = v; return 0.f; }
        v = add(eight, v);
        if (!(rank & 16)) { sixteen = v; return 0.f; }
        return add(sixteen, v);
    }
};
}
#undef Q8_HD

// CUDA kernel ABI (not a launcher): launch ceil(n_out/16) blocks of 32 threads,
// no dynamic shared memory. qs: n_out*2048 signed bytes; d: n_out*64
// binary16 scales; x: six columns of 64 Q8_1 blocks, each 36 bytes
// (binary16 d at byte 0, unused binary16 sum at byte 2, 32 signed bytes at 4).
// y: column-major [6][n_out]. qs and x require 4-byte alignment. No aliasing.
#ifdef __CUDACC__
#include <cuda_fp16.h>
extern "C" __global__ void deep256_q8_k16(const int8_t* qs, const __half* d,
                                          const uint8_t* x, float* y, int n_out);
#endif
