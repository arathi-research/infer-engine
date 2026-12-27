"""Append private one-row controls and the K=512 challenger to stock AVX2."""

from deep256_vnni_build import overlay, replace_once, section


_HOT_PATH = r'''
namespace {

template <int G>
__attribute__((target("avxvnni"), always_inline)) inline void single_q4_pair(
    const uint8_t* w, const uint8_t* a, const uint32_t* sc,
    __m256i mask, __m256i& lo, __m256i& hi) {
    const __m256i q = d2_::ld256(w + 16 + 32 * G);
    const __m256i low = _mm256_and_si256(q, mask);
    const __m256i high = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask);
    lo = _mm256_dpwssd_avx_epi32(lo, _mm256_maddubs_epi16(low, d2_::ld256(a + 4 + 64 * G)),
                                d2_::bcast16p(sc + 2 * G));
    hi = _mm256_dpwssd_avx_epi32(hi, _mm256_maddubs_epi16(high, d2_::ld256(a + 36 + 64 * G)),
                                d2_::bcast16p(sc + 2 * G + 1));
}

}  // namespace

// Selected only for exactly two blocks and with AVX-VNNI available.
__attribute__((target("avxvnni"), noinline)) void dot_q4_K_q8_K_vnni_k512(
    int, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const auto* x = static_cast<const uint8_t*>(vx);
    const auto* y = static_cast<const uint8_t*>(vy);
    const auto* x1 = x + 144;
    const auto* y1 = y + 292;
    d2_::prefetch2(x + 3 * 144);
    d2_::prefetch2(x + 4 * 144);

    alignas(32) uint32_t sc0[8], sc1[8];
    const __m256i m0 = d2_::unpack_scales_mins(x + 4, sc0);
    const __m256i m1 = d2_::unpack_scales_mins(x1 + 4, sc1);
    const __m256i mask = _mm256_set1_epi8(0x0f);
    __m256i lo0 = _mm256_setzero_si256(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    // Four independent integer chains. Pair sums fit int16 even at -128;
    // each complete block's lane is bounded by 8 * 4 * 63 * 15 * 128.
    single_q4_pair<0>(x, y, sc0, mask, lo0, hi0);
    single_q4_pair<0>(x1, y1, sc1, mask, lo1, hi1);
    single_q4_pair<1>(x, y, sc0, mask, lo0, hi0);
    single_q4_pair<1>(x1, y1, sc1, mask, lo1, hi1);
    single_q4_pair<2>(x, y, sc0, mask, lo0, hi0);
    single_q4_pair<2>(x1, y1, sc1, mask, lo1, hi1);
    single_q4_pair<3>(x, y, sc0, mask, lo0, hi0);
    single_q4_pair<3>(x1, y1, sc1, mask, lo1, hi1);

    const float da0 = d2_::ldf(y), da1 = d2_::ldf(y1);
    __m256 acc = d2_::acc_step(_mm256_setzero_ps(), h2f(d2_::ld16(x)) * da0, _mm256_add_epi32(lo0, hi0));
    acc = d2_::acc_step(acc, h2f(d2_::ld16(x1)) * da1, _mm256_add_epi32(lo1, hi1));
    __m256 accm = _mm256_setzero_ps();
#ifndef D2_NO_MIN
    const float dm0 = h2f(d2_::ld16(x + 2)) * da0;
    const float dm1 = h2f(d2_::ld16(x1 + 2)) * da1;
    accm = _mm256_fmadd_ps(_mm256_set1_ps(dm0), _mm256_cvtepi32_ps(d2_::min_lanes4(m0, y + 260)), accm);
    accm = _mm256_fmadd_ps(_mm256_set1_ps(dm1), _mm256_cvtepi32_ps(d2_::min_lanes4(m1, y1 + 260)), accm);
#endif
    *s = d2_::tree8(acc) - d2_::tree4_even(accm);
}
'''


def make_source(installed_dot_cpp_text: str) -> str:
    """Keep the installed TU verbatim; import only #51's one-row additions."""
    prior = overlay(installed_dot_cpp_text)
    target_inline = '__attribute__((target("avxvnni"), always_inline)) inline '
    target_row = '__attribute__((target("avxvnni"), noinline)) void '
    lanes = section(prior, target_inline + '__m256i q4_K_lanes_vnni(', '// the fifth bit of sub-block J:')
    block = section(prior, target_inline + 'void q4_K_block_vnni(', '}  // namespace d2_\n\nvoid dot_q4_K_q8_K_opt')
    generic = section(prior, target_row + 'dot_q4_K_q8_K_vnni(', target_row + 'dot_q4_K_q8_K_x4_vnni(')
    generic = replace_once(generic, '''
#ifdef DEEP256_VNNI_COUNTS
    deep256_count_one.fetch_add(1, std::memory_order_relaxed);
#endif
''', '')
    enabled = section(prior, 'static bool q4_vnni_enabled() noexcept {', 'DotTable avx2_dot_table() noexcept {')
    return (installed_dot_cpp_text + '''
#include <cstdlib>
#include <cstring>

namespace strata::quant::avx2 {
namespace d2_ {

''' + lanes + block + '}  // namespace d2_\n\n' + generic + _HOT_PATH + '\n' + enabled + '''
// Like the installed AVX2 tier, the caller must already have checked AVX2.
DotFn select_q4_K_q8_K_single(int n) noexcept {
    if (!q4_vnni_enabled()) return dot_q4_K_q8_K_opt;
    return n == 512 ? dot_q4_K_q8_K_vnni_k512 : dot_q4_K_q8_K_vnni;
}

}  // namespace strata::quant::avx2
''')
