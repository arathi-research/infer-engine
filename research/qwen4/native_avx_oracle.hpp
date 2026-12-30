#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace native_avx {

inline constexpr int blocks = 8, block_bytes = 136, row_bytes = blocks * block_bytes;
inline constexpr int rows = 64, prefetch_pad = 2176;
inline constexpr std::int8_t codebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct Q8 {
    float d;
    std::int8_t qs[256];
    std::int16_t bsums[16];
};
static_assert(sizeof(Q8) == 292 && std::numeric_limits<float>::is_iec559);
using Kernel = void (*)(const std::uint8_t*, const Q8* const*, float*);

// IQ4_XS bytes are little-endian. Only finite binary16 inputs are generated.
inline float finite_half(unsigned h) {
    const int e = (h >> 10) & 31;
    const float mantissa = float((h & 1023) + (e ? 1024 : 0));
    return std::ldexp(h & 32768 ? -mantissa : mantissa, e ? e - 25 : -24);
}

// One token, direct indexed decode. A maddubs pair is bounded by 2*127*128;
// an int32 lane by 32*127*128*32. No saturating or overflowing cases.
inline float reference(const std::uint8_t* row, const Q8* token) {
    float acc[8]{};
    for (int i = 0; i < blocks; ++i) {
        const auto* b = row + i * block_bytes;
        int sums[8]{};
        for (int k = 0; k < 256; ++k) {
            const int g = k / 32;
            const int hi = (b[2 + g / 4] >> (2 * (g % 4))) & 3;
            const int lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
            const int packed = b[8 + 16 * g + k % 16];
            const int w = codebook[k % 32 < 16 ? packed & 15 : packed >> 4];
            const int a = token[i].qs[k];
            // Negating -128 with VPSIGNB gives -128, not +128.
            const int product = w < 0 && a == -128 ? -w * a : w * a;
            sums[(k / 4) % 8] += product * (16 * hi + lo - 32);
        }
        const float d = finite_half(b[0] + 256u * b[1]) * token[i].d;
        for (int l = 0; l < 8; ++l) acc[l] = std::fma(d, float(sums[l]), acc[l]);
    }
    // Non-EX: lo + hi, then two adjacent-pair horizontal adds.
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
}

namespace detail {

// Independent grouped scalar model of the packed-dword scale expansion. The
// deliberate faults must each be visible in actual output bits for each NT.
enum class Fault { none, permute, nowrap, ggml, split };

template<int NT>
inline void grouped(const std::uint8_t* row, const Q8* const* y, float* out, Fault fault) {
    float acc[NT][8]{};
    for (int i = 0; i < blocks; ++i) {
        const auto* b = row + i * block_bytes;
        const unsigned high = b[2] | (b[3] << 8);
        const unsigned low = b[4] | (b[5] << 8) | (b[6] << 16) | (unsigned(b[7]) << 24);
        int sums[NT][8]{};
        for (int g = 0; g < 8; ++g) {
            const int index = fault == Fault::permute ? g ^ 1 : g;
            const int sc = int(((low >> (4 * index)) & 15) | (((high >> (2 * index)) & 3) << 4)) - 32;
            for (int lane = 0; lane < 8; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const int pos = 4 * lane + j;
                    const int w = codebook[(b[8 + 16 * g + pos % 16] >> (pos / 16 * 4)) & 15];
                    for (int t = 0; t < NT; ++t) {
                        int a = y[t][i].qs[g * 32 + pos];
                        if (w < 0) a = -a;
                        if (fault != Fault::nowrap) a = std::int8_t(a);
                        sums[t][lane] += std::abs(w) * a * sc;
                    }
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float scale = finite_half(b[0] | (b[1] << 8)) * y[t][i].d;
            for (int l = 0; l < 8; ++l) {
                auto& v = acc[t][l];
                const float sum = float(sums[t][l]);
                v = fault == Fault::split ? scale * sum + v : std::fma(scale, sum, v);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        auto* v = acc[t];
        for (int j = 0; j < 4; ++j) v[j] += v[j + 4];
        const int p = fault == Fault::ggml ? 2 : 1;
        out[t] = (v[0] + v[p]) + (v[3 - p] + v[3]);
    }
}

inline void fixture(int r, std::uint8_t* row, Q8* act) {
    unsigned seed = 0x91ce307bu + r;
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    constexpr unsigned edges[] = {0, 0x8000, 1, 0x83ff, 0x0400, 0x3c00, 0x7bff, 0xfbff};
    for (int i = 0; i < blocks; ++i) {
        auto* b = row + i * block_bytes;
        const unsigned fraction_sign = next() & 0x83ffu;
        const unsigned h = r == 0 ? edges[i] : fraction_sign | ((8 + next() % 9) << 10);
        b[0] = std::uint8_t(h);
        b[1] = std::uint8_t(h >> 8);
        std::memset(b + 2, 0, 6);
        for (int g = 0; g < 8; ++g) {
            // All 64 encodings at each group position, including -32, 0 and +31.
            const int s = (r + 17 * g + 9 * i) % 64;
            b[2 + g / 4] |= (s >> 4) << (2 * (g % 4));
            b[4 + g / 2] |= (s & 15) << (4 * (g % 2));
            for (int j = 0; j < 16; ++j) b[8 + g * 16 + j] = j ? std::uint8_t(next()) : 0xf0;
        }
        if (!act) continue; // Streaming rows within a batch reuse its activation group.
        for (int t = 0; t < 4; ++t) {
            auto& a = act[t * blocks + i];
            a.d = float(1 + next() % 10000) / ((i + t) % 2 ? -310003.f : 310003.f);
            for (int j = 0; j < 16; ++j) {
                int sum = 0;
                for (int k = 0; k < 16; ++k) {
                    auto& q = a.qs[16 * j + k];
                    q = k ? std::int8_t(next()) : -128;
                    sum += q;
                }
                a.bsums[j] = std::int16_t(sum);
            }
        }
    }
}

template<int NT>
inline bool check_width(Kernel stock, Kernel expand) {
    static_assert(NT == 4 || NT == 2);
    alignas(64) std::uint8_t storage[32 + row_bytes + prefetch_pad]{};
    alignas(64) Q8 act[4 * blocks]{};
    const Q8* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = act + t * blocks;
    unsigned detected = 0;
    for (int r = 0; r < rows; ++r) {
        auto* row = storage + r % 32;
        fixture(r, row, act);
        float expected[NT];
        for (int t = 0; t < NT; ++t) {
            expected[t] = reference(row, y[t]);
            if (!std::isfinite(expected[t])) return false;
        }
        // Misalign output relative to a vector and poison both sides and payload.
        alignas(32) std::array<float, NT + 16> buffer;
        float* out = buffer.data() + 7;
        constexpr float guard = -0x1.123456p+100f;
        auto matches = [&] {
            for (int j = 0; j < NT + 16; ++j) {
                if ((j < 7 || j >= 7 + NT) && buffer[j] != guard) return false;
            }
            return std::memcmp(expected, out, sizeof expected) == 0;
        };
        buffer.fill(guard);
        grouped<NT>(row, y, out, Fault::none);
        if (!matches()) return false;
        if (r == 0) {
            out[NT] = 0.f;
            if (matches()) return false;
            out[NT] = guard;
            out[0] = std::nextafter(out[0], guard);
            if (matches()) return false;
        }
        for (Fault f : {Fault::permute, Fault::nowrap, Fault::ggml, Fault::split}) {
            const unsigned bit = 1u << (int(f) - 1);
            if (detected & bit) continue;
            grouped<NT>(row, y, out, f);
            if (!matches()) detected |= bit;
        }
        for (Kernel kernel : {stock, expand}) {
            if (!kernel) continue;
            buffer.fill(guard);
            kernel(row, y, out);
            if (!matches()) return false;
        }
    }
    return detected == 15;
}

} // namespace detail

inline bool scalar_checks() {
    return detail::check_width<4>(nullptr, nullptr) && detail::check_width<2>(nullptr, nullptr);
}

} // namespace native_avx
