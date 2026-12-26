// Compile once, without global -mavxvnni. Both arms use the stock row loops.
#include "iq_avx2.cpp"

#if !STRATA_AVXVNNI
#error "Build the IQ4 screen with -DSTRATA_AVXVNNI=1"
#endif

namespace strata::kernels::cpu {
namespace {

// Like stock's 118/121/122 variants, this is a local decoder tag, not a GGML type.
template <> struct Fmt32<123> : Fmt32<23> {
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) {
        const int h = 2 * j + half;
        // Low nibbles in the lower lane, high nibbles in the upper. Mask after
        // shifting so the adjacent byte never affects the shuffle's zero bit.
        const __m256i packed = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + 16 * h)));
        const __m256i shifts = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
        const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(packed, shifts), _mm256_set1_epi8(15));
        const __m256i values = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
        const __m256i q4 = _mm256_shuffle_epi8(values, idx);
        g = _mm256_abs_epi8(q4);
        // VPSIGNB only distinguishes negative, zero and positive control bytes.
        sgn = q4;
        const int lo = (b[4 + j] >> (4 * half)) & 15;
        const int hi = (u16(b + 2) >> (2 * h)) & 3;
        sc = sc32((lo | (hi << 4)) - 32);
    }
};

template <int TY, int NT, bool VNNI>
void run_rows(const uint8_t* weights, const block_q8_K* activations, float* results, int rows) {
    constexpr int blocks = 8;
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = activations + t * blocks;
    for (int r = 0; r < rows; ++r) {
        if constexpr (VNNI) vnni::row_dot<TY, NT>(weights, blocks, y, results);
        else plain::row_dot<TY, NT>(weights, blocks, y, results);
        weights += blocks * Fmt32<TY>::bytes;
        results += NT;
    }
}

template <int TY, int NT>
constexpr auto select_rows(bool vnni) {
    return vnni ? run_rows<TY, NT, true> : run_rows<TY, NT, false>;
}

} // namespace
} // namespace strata::kernels::cpu

// Caller checks AVX2/FMA/F16C and, for vnni=true, AVX-VNNI (not AVX512-VNNI).
extern "C" void iq4_rows(bool candidate, bool vnni, int nt, const unsigned char* weights,
                         const block_q8_K* activations, float* results, int rows) {
    using namespace strata::kernels::cpu;
    if (nt != 1 && nt != 4) std::abort();
    const auto run = candidate ? (nt == 1 ? select_rows<123, 1>(vnni) : select_rows<123, 4>(vnni))
                               : (nt == 1 ? select_rows<23, 1>(vnni) : select_rows<23, 4>(vnni));
    run(weights, activations, results, rows);
}
