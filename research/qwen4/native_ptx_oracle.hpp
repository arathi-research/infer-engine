#pragma once

#include "deep256_scale_oracle.hpp"

#include <cfenv>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace native_ptx {
namespace q = q8scale;
constexpr int THREADS = 256, ROWS = THREADS / 32, PAIRS = q::T / 2 * q::BLOCKS;
constexpr int SHARED_BYTES = q::T * q::K + q::T * q::BLOCKS * sizeof(float);
static_assert(q::T == 6 && q::BLOCKS == 64 && PAIRS == 192 && SHARED_BYTES == 13824);

struct alignas(8) ScalePair { float v[2]; };
static_assert(sizeof(ScalePair) == 8 && alignof(ScalePair) == 8);

#ifdef __CUDACC__
#define NATIVE_PTX_HD __host__ __device__
#else
#define NATIVE_PTX_HD
#endif
// Producer: thread slot writes a whole pair. Consumer: lanes 2i and 2i+1
// both read that same pair for their two halves of one 32-byte block.
NATIVE_PTX_HD constexpr int record(int slot, int half) {
    return slot + (slot / q::BLOCKS + half) * q::BLOCKS;
}
NATIVE_PTX_HD constexpr int slot_for(int plane, int block) {
    return plane * q::BLOCKS + block;
}
#undef NATIVE_PTX_HD

inline void need(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline int grid(int n) { return std::min(n / ROWS, 492); }

struct alignas(16) Staged {
    uint8_t quant[q::T * q::K];
    ScalePair scale[PAIRS];
};
static_assert(offsetof(Staged, scale) == 12288 && sizeof(Staged) == SHARED_BYTES);

inline void stage(Staged& s, const uint8_t* x) {
    for (int r = 0; r < q::T * q::BLOCKS; ++r)
        std::memcpy(s.quant + 32 * r, x + q::X_BLOCK * r + 4, 32);
    for (int slot = 0; slot < PAIRS; ++slot) {
        for (int h = 0; h < 2; ++h) {
            const int r = record(slot, h);
            need(r >= 0 && r < q::T * q::BLOCKS, "scale source out of range");
            s.scale[slot].v[h] = q::binary16(q::le16(x + q::X_BLOCK * r));
        }
    }
}

inline void check_layout() {
    // Distinct exact half values, unlike the repeated extrema of the real
    // fixture. Check physical offsets too: inverse indexing bugs must not cancel.
    std::array<uint8_t, q::X_BYTES> x{};
    for (int r = 0; r < q::T * q::BLOCKS; ++r) {
        q::put16(x.data() + r * q::X_BLOCK, uint16_t(0x3c00 + r));
        q::put16(x.data() + r * q::X_BLOCK + 2, 0xfbff);
    }
    Staged s;
    stage(s, x.data());
    for (int j = 0; j < q::T; ++j) {
        for (int b = 0; b < q::BLOCKS; ++b) {
            const int slot = slot_for(j / 2, b);
            need(slot >= 0 && slot < PAIRS, "scale load out of range");
            const size_t offset = offsetof(Staged, scale) + sizeof(ScalePair) * slot;
            need(offset == 12288 + size_t(j / 2) * 512 + size_t(b) * 8, "misplaced pair");
            const float expected = 1.f + float(64 * j + b) * 0x1p-10f;
            need(s.scale[slot].v[j % 2] == expected, "wrong Q8_1 record or scale half");
        }
    }
}

inline void mirror_row(const q::Inputs& f, const Staged& s, int row, q::Frame& y) {
    const auto* w = f.qs() + row * q::K;
    const auto* d = f.scales() + row * q::BLOCKS * 2;
    // Visit lane zero's XOR tree depth first. The scalar reference instead
    // iterates natural blocks and reduces a flat lane array one stride at a time.
    q8k16::Tree tree[q::T]{};
    for (int rank = 0; rank < 32; ++rank) {
        const int lane = q8k16::leaf(rank);
        float acc[q::T]{};
        for (int pass = 0; pass < 4; ++pass) {
            const int chunk = lane + pass * 32, b = chunk / 2;
            const float dw = q::binary16(q::le16(d + 2 * b));
            const auto* wv = w + 16 * chunk;
            for (int plane = 0; plane < q::T / 2; ++plane) {
                const auto& pair = s.scale[slot_for(plane, b)];
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * plane + h;
                    const auto* xv = s.quant + j * q::K + 16 * chunk;
                    int dot = 0;
                    for (int i = 0; i < 16; ++i)
                        dot += q::signed_byte(wv[i]) * q::signed_byte(xv[i]);
                    acc[j] = std::fma(q::mul(dw, pair.v[h]), float(dot), acc[j]);
                }
            }
        }
        for (int j = 0; j < q::T; ++j) {
            const float v = tree[j].fold(rank, acc[j]);
            if (rank == 31) y.data()[j * f.n + row] = q::bits(v);
        }
    }
}

inline void mirror(const q::Inputs& f, q::Frame& y) {
    need((f.n == 512 || f.n == 8192) && y.cells == f.cells(), "wrong Q8 probe shape");
    Staged s;
    stage(s, f.x());
    const int blocks = grid(f.n);
    for (int cta = 0; cta < blocks; ++cta)
        for (int group = cta; group < f.n / ROWS; group += blocks)
            for (int warp = 0; warp < ROWS; ++warp)
                mirror_row(f, s, group * ROWS + warp, y);
}

inline bool exact(const q::Frame& y, const std::vector<uint32_t>& expected) {
    return y.cells == expected.size() && y.guards() &&
           !q::mismatches(y.data(), expected.data(), y.cells);
}

inline void run_host(std::ostream& out) {
    need(std::fegetround() == FE_TONEAREST, "round-to-nearest required");
    check_layout();
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << '{';
    q::json_prefix(json);
    json << ",\"mode\":\"host\",\"threads\":" << THREADS << ",\"shared_bytes\":" << SHARED_BYTES
         << ",\"shapes\":[";
    for (int n : q::SHAPES) {
        const q::Inputs original(n);
        const auto ref = q::reference(original).output;
        // Keep the oracle's guarded bytes separate: digests are for reporting,
        // not an equality test for the inputs consumed by the mirror.
        const q::Inputs f = original;
        need(ref.front() == q::bits(0x1.ff8008p+56f) && ref[2 * n] == 0, "bad scalar anchors");
        size_t checks = 0;
        for (uint8_t poison : q::POISONS) {
            q::Frame y(f.cells(), poison);
            mirror(f, y);
            need(exact(y, ref), "paired-scale output or guard mismatch");
            need(f.guards() && f.weights == original.weights && f.activations == original.activations,
                 "input corruption");
            ++checks;

            // Negative controls use the same checker as the positive run.
            y.words.back() ^= 1;
            need(!exact(y, ref), "missed guard corruption");
            y.words.back() ^= 1;
            y.data()[2 * n] ^= 0x80000000u;
            need(!exact(y, ref), "missed signed zero corruption");
            y.data()[2 * n] ^= 0x80000000u;
            Staged swapped;
            stage(swapped, f.x());
            std::swap(swapped.scale[0].v[0], swapped.scale[0].v[1]);
            mirror_row(f, swapped, 0, y);
            need(!exact(y, ref), "missed reversed token pair");
        }
        q::Digest output;
        output.words(ref);
        if (n != q::SHAPES.front()) json << ',';
        json << "{\"n\":" << n << ",\"grid\":" << grid(n) << ",\"output_cells\":" << ref.size()
             << ",\"input_digest\":";
        q::hex(json, q::input_hash(original));
        json << ",\"output_digest\":";
        q::hex(json, output);
        json << ",\"checks\":" << checks << '}';
    }
    out << json.str() << "],\"exact\":true}\n";
}
} // namespace native_ptx
