#pragma once

// Synthetic binary16/Q8 fixture and independent scalar reference for #75.
// This header is also compiled by NVCC; no host half type is required.
#include "deep256_q8_split.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <ostream>
#include <vector>

namespace q8scale {
constexpr int K = 2048, T = 6, BLOCKS = K / 32, X_BLOCK = 36, SPLITS = 4;
constexpr std::array<int, 2> SHAPES{512, 8192};
constexpr std::array<uint8_t, 2> POISONS{0x5a, 0xa5};
constexpr size_t GUARD = 256, X_BYTES = T * BLOCKS * X_BLOCK;
constexpr uint8_t INPUT_GUARD = 0x6d;
static_assert(K == q8k16::K && T == q8k16::COLS && BLOCKS == q8k16::BLOCKS);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline uint16_t le16(const uint8_t* p) { return uint16_t(p[0] | (unsigned(p[1]) << 8)); }
inline void put16(uint8_t* p, uint16_t x) {
    p[0] = uint8_t(x);
    p[1] = uint8_t(x >> 8);
}
inline int signed_byte(uint8_t x) { return x < 128 ? int(x) : int(x) - 256; }
inline uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
inline float from_bits(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
inline float binary16(uint16_t h) {
    // All fixture scales are finite, including both zeros and subnormals.
    const unsigned exponent = (h >> 10) & 31;
    const unsigned frac = h & 1023;
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    if (!exponent) {
        if (!frac) return from_bits(sign);
        const float magnitude = float(frac) * 0x1p-24f;
        return h & 0x8000 ? -magnitude : magnitude;
    }
    return from_bits(sign | ((exponent + 112) << 23) | (frac << 13));
}
inline float add(float a, float b) { volatile float v = a + b; return v; }
inline float mul(float a, float b) { volatile float v = a * b; return v; }

struct Rng {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

inline uint16_t mixed_scale(Rng& rng) {
    constexpr std::array<uint16_t, 16> table{
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
        0x3555, 0xb555, 0x3c00, 0xbc00, 0x4000, 0xc800, 0x7bff, 0xfbff};
    return table[rng.next() % table.size()];
}

struct Inputs {
    int n;
    std::vector<uint8_t> weights, activations;
    size_t quant_bytes() const { return size_t(n) * K; }
    size_t weight_bytes() const { return quant_bytes() + size_t(n) * BLOCKS * 2; }
    size_t cells() const { return size_t(n) * T; }
    const uint8_t* qs() const { return weights.data() + GUARD; }
    const uint8_t* scales() const { return qs() + quant_bytes(); }
    const uint8_t* x() const { return activations.data() + GUARD; }

    explicit Inputs(int rows) : n(rows), weights(weight_bytes() + 2 * GUARD, INPUT_GUARD),
                                 activations(X_BYTES + 2 * GUARD, INPUT_GUARD) {
        auto* quant = weights.data() + GUARD;
        auto* d = quant + quant_bytes();
        Rng w{0x7d339a61u}, a{0x921ba473u};
        for (int r = 0; r < n; ++r) {
            for (int b = 0; b < BLOCKS; ++b) {
                uint16_t scale = mixed_scale(w);
                switch (r) {
                case 0: scale = 0x7bff; break;
                case 1: scale = 0xfbff; break;
                case 2: scale = 0x8000; break;
                case 3: scale = b % 2 ? 0x8001 : 0x0001; break;
                case 4: scale = 0x3c00; break;
                case 5: scale = 0x0000; break;
                }
                put16(d + (size_t(r) * BLOCKS + b) * 2, scale);
                for (int j = 0; j < 32; ++j) {
                    const uint8_t v = uint8_t(w.next());
                    quant[size_t(r) * K + b * 32 + j] = r == 0 ? 128 : r == 1 || r == 4 ? 127 : v;
                }
            }
        }
        auto* xq = activations.data() + GUARD;
        for (int c = 0; c < T; ++c) {
            for (int b = 0; b < BLOCKS; ++b) {
                auto* p = xq + (c * BLOCKS + b) * X_BLOCK;
                uint16_t scale = mixed_scale(a);
                switch (c) {
                case 0: scale = 0x7bff; break;
                case 1: scale = 0xfbff; break;
                case 2: scale = b % 2 ? 0x8000 : 0x0000; break;
                case 3: scale = b % 2 ? 0x8001 : 0x0001; break;
                case 4: scale = 0xbc00; break;
                }
                put16(p, scale);
                // The Q8_1 sum is not used by either dot path. Give it a
                // distinct finite value so reading the wrong half is detectable.
                put16(p + 2, uint16_t(0x4100 | (a.next() & 255)));
                for (int j = 0; j < 32; ++j) {
                    const uint8_t v = uint8_t(a.next());
                    p[4 + j] = c == 0 ? 128 : c == 1 ? 127 : c == 4 ? (j < 16 ? 127 : 129) : v;
                }
            }
        }
    }

    bool guards() const {
        const auto guarded = [](const auto& frame) {
            const auto eq = [](uint8_t b) { return b == INPUT_GUARD; };
            return std::all_of(frame.begin(), frame.begin() + GUARD, eq) &&
                   std::all_of(frame.end() - GUARD, frame.end(), eq);
        };
        return guarded(weights) && guarded(activations);
    }
};

struct Result {
    std::vector<uint32_t> output, partial;
    explicit Result(size_t n) : output(n), partial(SPLITS * n) {}
};

// Model the installed 32 lanes in natural order. Each lane does four FMA
// steps, then the stock shuffle distances are 16, 8, 4, 2, 1. Just before
// distance 2, the split ABI stores surviving lanes 0, 2, 1, 3 in that order
// (depth-first subtrees); do not use the producer's rank, leaf or folds here.
inline Result reference(const Inputs& f) {
    Result result(f.cells());
    for (int c = 0; c < T; ++c) {
        const auto* x = f.x() + c * BLOCKS * X_BLOCK;
        std::array<float, BLOCKS> dx{};
        for (int b = 0; b < BLOCKS; ++b) dx[b] = binary16(le16(x + b * X_BLOCK));
        for (int r = 0; r < f.n; ++r) {
            const auto* w = f.qs() + size_t(r) * K;
            const auto* d = f.scales() + size_t(r) * BLOCKS * 2;
            std::array<float, 32> lane{};
            for (int b = 0; b < BLOCKS; ++b) {
                const auto* wb = w + b * 32;
                const auto* xb = x + b * X_BLOCK + 4;
                int lo = 0, hi = 0;
                for (int j = 0; j < 16; ++j) {
                    lo += signed_byte(wb[j]) * signed_byte(xb[j]);
                    hi += signed_byte(wb[j + 16]) * signed_byte(xb[j + 16]);
                }
                const float scale = mul(binary16(le16(d + b * 2)), dx[b]);
                const int tid = 2 * (b % 16);
                lane[tid] = std::fma(scale, float(lo), lane[tid]);
                lane[tid + 1] = std::fma(scale, float(hi), lane[tid + 1]);
            }
            const size_t out = size_t(c) * f.n + r;
            for (int stride = 16; stride; stride /= 2) {
                for (int i = 0; i < stride; ++i) lane[i] = add(lane[i], lane[i + stride]);
                if (stride == 4) {
                    constexpr int roots[SPLITS]{0, 2, 1, 3};
                    for (int s = 0; s < SPLITS; ++s)
                        result.partial[size_t(s) * f.cells() + out] = bits(lane[roots[s]]);
                }
            }
            result.output[out] = bits(lane[0]);
        }
    }
    return result;
}

struct Frame {
    static constexpr size_t PAD = GUARD / sizeof(uint32_t);
    size_t cells;
    std::vector<uint32_t> words;
    uint32_t poison;
    static uint32_t fill_word(uint8_t value) { return uint32_t(value) * 0x01010101u; }
    Frame(size_t n, uint8_t value) : cells(n), words(n + 2 * PAD, fill_word(value)), poison(fill_word(value)) {}
    uint32_t* data() { return words.data() + PAD; }
    const uint32_t* data() const { return words.data() + PAD; }
    bool guards() const {
        const auto ok = [this](uint32_t x) { return x == poison; };
        return std::all_of(words.begin(), words.begin() + PAD, ok) &&
               std::all_of(words.end() - PAD, words.end(), ok);
    }
    size_t changed() const {
        return size_t(std::count_if(data(), data() + cells, [this](uint32_t w) { return w != poison; }));
    }
};

inline size_t mismatches(const uint32_t* a, const uint32_t* b, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) count += a[i] != b[i];
    return count;
}

struct Digest {
    uint64_t value{0xcbf29ce484222325ULL};
    void byte(uint8_t b) { value = (value ^ b) * 0x100000001b3ULL; }
    void bytes(const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) byte(p[i]); }
    void words(const std::vector<uint32_t>& v) {
        for (uint32_t w : v) for (int s = 0; s < 32; s += 8) byte(uint8_t(w >> s));
    }
};
inline Digest input_hash(const Inputs& f) {
    Digest d;
    d.bytes(f.qs(), f.weight_bytes());
    d.bytes(f.x(), X_BYTES);
    return d;
}
inline void hex(std::ostream& out, Digest d) {
    out << '"' << std::hex << std::setw(16) << std::setfill('0') << d.value << std::dec << '"';
}
inline void json_prefix(std::ostream& out) {
    out << "\"schema\":1,\"k\":" << K << ",\"t\":" << T << ",\"poisons\":["
        << int(POISONS[0]) << ',' << int(POISONS[1]) << ']';
}
inline void json_shape(std::ostream& out, const Inputs& f, Digest inputs, const Result& ref) {
    Digest y, p;
    y.words(ref.output);
    p.words(ref.partial);
    out << "\"n\":" << f.n << ",\"output_cells\":" << ref.output.size()
        << ",\"partial_cells\":" << ref.partial.size() << ",\"input_digest\":";
    hex(out, inputs);
    out << ",\"output_digest\":";
    hex(out, y);
    out << ",\"partial_digest\":";
    hex(out, p);
}
} // namespace q8scale
