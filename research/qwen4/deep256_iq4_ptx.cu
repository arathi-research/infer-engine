// Offline IQ4_XS code-byte screen. The host builds the same routines with a
// scalar model of generic PTX prmt.b32 and CUDA's masked __byte_perm.
#include <stdint.h>

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
#else
#include <cstdio>
#include <random>
#define __device__
#define __forceinline__ inline
uint32_t perm(uint32_t a, uint32_t b, uint32_t s) {
    const uint64_t bytes = a | (uint64_t(b) << 32);
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i, s >>= 4) {
        uint32_t v = (bytes >> (8 * (s & 7))) & 255;
        if (s & 8) v = (v & 128) ? 255 : 0;
        r |= v << (8 * i);
    }
    return r;
}
uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    return perm(a, b, s & 0x7777);
}
#endif
#include "stock.cuh"

static_assert(sizeof(book) / sizeof(*book) == 16);
constexpr uint32_t pack(int start) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(uint8_t(book[start + i])) << (8 * i);
    return v;
}

// Unsigned lower-half bytes exceed their upper partners by 128..154.
// Split the difference into 127 and 1..27. Both have clear sign bits,
// so PRMT sign-fill zeros both for codes >= 8. The sum never carries
// between bytes. Only the base lookup needs a masked selector.
__device__ __forceinline__ uint32_t delta4(uint32_t s, const uint32_t (&t)[4]) {
    constexpr uint32_t bias = 0x7f7f7f7fu;
    return __byte_perm(t[2], t[3], s) + perm(bias, bias, s)
         + perm(t[0] - t[2] - bias, t[1] - t[3] - bias, s);
}

template<bool Delta>
__device__ __forceinline__ void unpack(uint32_t q, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t t[] = {pack(0), pack(4), pack(8), pack(12)};
    if constexpr (Delta) {
        const uint32_t a = delta4(q, t), b = delta4(q >> 16, t);
        lo = __byte_perm(a, b, 0x6420);
        hi = __byte_perm(a, b, 0x7531);
    } else {
        i8_table16(q, t, lo, hi);
    }
}

#ifdef __CUDACC__
// One thread decodes the four words of a 32-value sub-block. Same load,
// output layout and stores; no scale, activation or dot-product work.
template<bool Delta>
__device__ __forceinline__ void decode(const uint4* in, uint4* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 q = in[i];
    uint4 lo, hi;
    unpack<Delta>(q.x, lo.x, hi.x);
    unpack<Delta>(q.y, lo.y, hi.y);
    unpack<Delta>(q.z, lo.z, hi.z);
    unpack<Delta>(q.w, lo.w, hi.w);
    out[2 * i] = lo;
    out[2 * i + 1] = hi;
}
extern "C" __global__ void stock(const uint4* in, uint4* out) { decode<false>(in, out); }
extern "C" __global__ void candidate(const uint4* in, uint4* out) { decode<true>(in, out); }
#else
bool check(uint32_t q) {
    uint32_t l, h, dl, dh;
    unpack<false>(q, l, h);
    unpack<true>(q, dl, dh);
    for (int i = 0; i < 4; ++i, q >>= 8) {
        const auto lo = uint8_t(book[q & 15]), hi = uint8_t(book[(q >> 4) & 15]);
        if (uint8_t(l >> (8 * i)) != lo || uint8_t(h >> (8 * i)) != hi ||
            uint8_t(dl >> (8 * i)) != lo || uint8_t(dh >> (8 * i)) != hi) return false;
    }
    return true;
}
int main() {
    // Cover every 4-nibble selector at both positions, including mixed halves.
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint32_t other = i ^ 0xffff;
        if (!check(i | (other << 16))) return 1;
    }
    constexpr unsigned seed = 57, mixed = 1000000;
    std::mt19937 rng(seed);
    for (unsigned i = 0; i < mixed; ++i) if (!check(rng())) return 1;
    std::printf("{\"selectors_per_half\":65536,\"mixed_words\":%u,\"mt19937_seed\":%u,"
                "\"stock_and_candidate_exact_vs_scalar\":true}\n", mixed, seed);
}
#endif
