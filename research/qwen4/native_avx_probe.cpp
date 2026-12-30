// Standalone reconstruction of Strata 3c7556d8b940b6547927767161afed78926ca7e6
// engine/src/kernels/cpu/iq_avx2.cpp Fmt32<23> and iq_avx2_rows.inl row_dot,
// non-EX grouped gate/up rows only. Not a measurement of engine dispatch.
#include "native_avx_oracle.hpp"
#include <cstdio>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NATIVE_AVX_X86 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define NATIVE_AVX_X86 0
#endif

namespace native_avx {
#if NATIVE_AVX_X86

__attribute__((target("xsave"), noinline)) inline bool ymm_enabled() {
    return (_xgetbv(0) & 6) == 6;
}

inline bool supported() {
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, a, b, c, d);
    constexpr unsigned required = bit_FMA | bit_F16C | bit_AVX | bit_XSAVE | bit_OSXSAVE;
    if ((c & required) != required || !ymm_enabled()) return false;
    __cpuid_count(7, 0, a, b, c, d);
    if (a < 1 || !(b & bit_AVX2)) return false;
    __cpuid_count(7, 1, a, b, c, d);
    return (a & (1u << 4)) != 0; // AVX-VNNI, not AVX512-VNNI
}

#define IQ4_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#define IQ4_INLINE IQ4_TARGET __attribute__((always_inline)) inline

namespace detail {

template<class T>
inline T load(const std::uint8_t* src) {
    T value;
    std::memcpy(&value, src, sizeof value);
    return value;
}

IQ4_INLINE __m256i expand_scales(const std::uint8_t* b) {
    const __m256i low = _mm256_srlv_epi32(_mm256_set1_epi32(load<int>(b + 4)),
        _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    const __m256i high = _mm256_srlv_epi32(_mm256_set1_epi32(load<std::uint16_t>(b + 2)),
        _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
    const __m256i codes = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi32(15)),
        _mm256_slli_epi32(_mm256_and_si256(high, _mm256_set1_epi32(3)), 4));
    const __m256i sc = _mm256_sub_epi32(codes, _mm256_set1_epi32(32));
    // Each dword must contain [s,s], not [s,sign extension].
    return _mm256_blend_epi16(sc, _mm256_slli_epi32(sc, 16), 0xaa);
}

// One 1088-byte row plus prefetch_pad readable bytes. Each y[t] has eight
// contiguous Q8 blocks. No alignment beyond the natural type requirements.
template<int NT, bool Expand>
IQ4_INLINE void row_dot(const std::uint8_t* row, const Q8* const* y, float* out) {
    static_assert(NT == 4 || NT == 2);
    __m256 acc[NT]{};
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codebook));
    const __m128i mask = _mm_set1_epi8(15);
    for (int i = 0; i < blocks; ++i) {
        const auto* b = row + i * block_bytes;
        _mm_prefetch(reinterpret_cast<const char*>(b + 2048), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b + 2112), _MM_HINT_T0);
        __m256i sums[NT]{};
        __m256i scales;
        if constexpr (Expand) scales = expand_scales(b);
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const int g = 2 * j + half;
                const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + 16 * g));
                const auto lo = _mm_shuffle_epi8(values, _mm_and_si128(bits, mask));
                const auto hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), mask));
                const auto q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const auto mag = _mm256_sign_epi8(q4, q4);
                const auto sign = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
                __m256i sc;
                if constexpr (Expand) {
                    sc = _mm256_permutevar8x32_epi32(scales, _mm256_set1_epi32(g));
                } else {
                    const int ls = ((b[4 + (g >> 1)] >> (4 * (g & 1))) & 15) |
                        (((load<std::uint16_t>(b + 2) >> (2 * g)) & 3) << 4);
                    sc = _mm256_set1_epi16(short(ls - 32));
                }
                for (int t = 0; t < NT; ++t) {
                    const auto* q = y[t][i].qs + 32 * g;
                    const auto act = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
                    const auto pairs = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(act, sign));
                    sums[t] = _mm256_dpwssd_avx_epi32(sums[t], pairs, sc);
                }
            }
        }
        const float dx = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(load<std::uint16_t>(b))));
        for (int t = 0; t < NT; ++t) {
            const auto scale = _mm256_set1_ps(dx * y[t][i].d);
            acc[t] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sums[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        auto s = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        s = _mm_hadd_ps(s, s);
        out[t] = _mm_cvtss_f32(_mm_hadd_ps(s, s));
    }
}

} // namespace detail
#else
inline bool supported() { return false; }
#endif
} // namespace native_avx

#if NATIVE_AVX_X86
#if defined(__clang__)
#define IQ4_ENTRY __attribute__((noinline))
#else
#define IQ4_ENTRY __attribute__((noipa))
#endif
#define IQ4_KERNEL(name, nt, expand) \
    extern "C" IQ4_TARGET IQ4_ENTRY void name(const std::uint8_t* row, \
            const native_avx::Q8* const* y, float* out) { \
        native_avx::detail::row_dot<nt, expand>(row, y, out); \
    }
IQ4_KERNEL(iq4_stock_t4, 4, false)
IQ4_KERNEL(iq4_expand_t4, 4, true)
IQ4_KERNEL(iq4_stock_t2, 2, false)
IQ4_KERNEL(iq4_expand_t2, 2, true)
#undef IQ4_KERNEL
#undef IQ4_ENTRY
#undef IQ4_INLINE
#undef IQ4_TARGET
#endif

#ifndef NATIVE_AVX_NO_MAIN
#if NATIVE_AVX_X86 && defined(__linux__)
#include <bit>
#include <chrono>
#include <cinttypes>
#include <sched.h>

namespace {
using namespace native_avx;
constexpr int batches = 4, panel_rows = batches * rows, repeats = 16, triplets = 17;

struct Measurements {
    std::uint64_t checksum = 14695981039346656037ull;
    std::int64_t ns[triplets][3]{};

    void print() const {
        std::printf("{\"checksum\":\"%016" PRIx64 "\",\"ns\":[", checksum);
        for (int j = 0; j < triplets; ++j) {
            std::printf("%s[%" PRId64 ",%" PRId64 ",%" PRId64 "]",
                        j ? "," : "", ns[j][0], ns[j][1], ns[j][2]);
        }
        std::fputs("]}", stdout);
    }
};

template<int NT>
bool measure(Kernel stock, Kernel expand, Measurements& result) {
    using Clock = std::chrono::steady_clock;
    constexpr int outputs = panel_rows * NT;
    alignas(64) std::uint8_t panel[panel_rows * row_bytes + prefetch_pad]{};
    alignas(64) Q8 act[batches][4 * blocks]{};
    const Q8* y[batches][NT];
    for (int b = 0; b < batches; ++b) {
        for (int t = 0; t < NT; ++t) y[b][t] = act[b] + t * blocks;
    }
    float expected[outputs];
    alignas(64) std::array<float, repeats * outputs + 32> buffer;
    float* out = buffer.data() + 16;
    constexpr float guard = -0x1.123456p+100f;
    const Kernel arms[] = {stock, expand, stock};
    for (int j = 0; j < triplets; ++j) {
        for (int r = 0; r < panel_rows; ++r) {
            auto* row = panel + r * row_bytes;
            const int batch = r / rows;
            detail::fixture(1 + j * panel_rows + r, row, r % rows ? nullptr : act[batch]);
            for (int t = 0; t < NT; ++t) {
                const float v = reference(row, y[batch][t]);
                if (!std::isfinite(v)) return false;
                expected[r * NT + t] = v;
            }
        }
        for (int arm = 0; arm < 3; ++arm) {
            const Kernel kernel = arms[arm];
            auto sweep = [&](float* dst) {
                for (int r = 0; r < panel_rows; ++r) {
                    kernel(panel + r * row_bytes, y[r / rows], dst + r * NT);
                }
            };
            auto intact = [&] {
                for (int n = 0; n < 16; ++n) {
                    if (buffer[n] != guard || out[outputs * repeats + n] != guard) return false;
                }
                return true;
            };
            buffer.fill(guard);
            sweep(out);
            if (!intact() || std::memcmp(expected, out, sizeof expected)) return false;
            buffer.fill(guard);
            const auto start = Clock::now();
            for (int n = 0; n < repeats; ++n) sweep(out + n * outputs);
            const auto elapsed = Clock::now() - start;
            result.ns[j][arm] = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            if (result.ns[j][arm] <= 0 || !intact()) return false;
            for (int n = 0; n < repeats; ++n) {
                if (std::memcmp(expected, out + n * outputs, sizeof expected)) return false;
            }
            for (int k = 0; k < repeats * outputs; ++k) {
                result.checksum ^= std::bit_cast<std::uint32_t>(out[k]);
                result.checksum *= 1099511628211ull;
            }
        }
    }
    return true;
}

int bench() {
    if (!supported()) {
        std::fputs("unsupported CPU or OS SIMD state\n", stderr);
        return 77;
    }
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) || CPU_COUNT(&set) != 1) {
        std::fputs("--bench requires affinity to one logical CPU\n", stderr);
        return 2;
    }
    int cpu = 0;
    while (!CPU_ISSET(cpu, &set)) ++cpu;
    Measurements primary, control;
    if (!measure<4>(iq4_stock_t4, iq4_expand_t4, primary) ||
        !measure<2>(iq4_stock_t2, iq4_expand_t2, control)) {
        std::fputs("invalid sample, output mismatch or guard failure\n", stderr);
        return 1;
    }
    std::printf("{\"mode\":\"bench\",\"ok\":true,\"k\":2048,\"rows\":%d,\"repeats\":%d,"
                "\"triplets\":%d,\"cpu\":%d,\"t4\":", panel_rows, repeats, triplets, cpu);
    primary.print();
    std::fputs(",\"t2\":", stdout);
    control.print();
    std::puts("}");
    return 0;
}
} // namespace
#endif

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
#if NATIVE_AVX_X86 && defined(__linux__)
        return bench();
#else
        std::fputs("--bench requires Linux x86-64\n", stderr);
        return 77;
#endif
    }
    if (argc != 2 || (std::strcmp(argv[1], "--scalar") && std::strcmp(argv[1], "--check"))) {
        std::fputs("usage: native_avx_probe --scalar | --check | --bench\n", stderr);
        return 2;
    }
    const bool check = std::strcmp(argv[1], "--check") == 0;
    const bool simd = check && native_avx::supported();
    bool ok = false;
    if (!check) ok = native_avx::scalar_checks();
#if NATIVE_AVX_X86
    if (simd) {
        ok = native_avx::detail::check_width<4>(iq4_stock_t4, iq4_expand_t4) &&
             native_avx::detail::check_width<2>(iq4_stock_t2, iq4_expand_t2);
    }
#endif
    const int count = ok ? native_avx::rows : 0;
    std::printf("{\"mode\":\"%s\",\"ok\":%s,\"k\":2048,\"rows\":%d,\"t4\":%d,\"t2\":%d,\"simd\":%s}\n",
                check ? "check" : "scalar", ok ? "true" : "false", count, 4 * count, 2 * count,
                simd ? "true" : "false");
    return check && !simd ? 77 : (ok ? 0 : 1);
}
#endif
