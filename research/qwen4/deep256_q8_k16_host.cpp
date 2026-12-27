#include "deep256_q8_k16.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace q8k16;
[[noreturn]] void fail(const char* what) { std::fprintf(stderr, "%s\n", what); std::exit(1); }
void require(bool ok, const char* what) { if (!ok) fail(what); }
uint32_t rng = 0x7d339a61u;
uint32_t next() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
int8_t sample() { return static_cast<int8_t>(int(next() % 256) - 128); }
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
// Exactly representable, finite binary16 scales, including negative and zero.
constexpr uint16_t hs[] = {0x3c00, 0xbc00, 0x3800, 0xb400, 0x3555, 0x0000, 0x4000, 0x0001, 0x7bff, 0x8000};
constexpr float fs[] = {1.f, -1.f, .5f, -.25f, 1365.f/4096.f, 0.f, 2.f, 0x1p-24f, 65504.f, -0.f};
float from_half(uint16_t h) {
    unsigned e = h >> 10 & 31, f = h & 1023;
    float v = e ? std::ldexp(float(1024 + f), int(e) - 25) : std::ldexp(float(f), -24);
    return h & 0x8000 ? -v : v;
}
float reduce(std::array<float, 32> a) {
    for (int o = 16; o; o >>= 1) {
        auto prev = a;
        for (int l = 0; l < 32; ++l) a[l] = prev[l] + prev[l ^ o];
    }
    return a[0];
}
}
int main() {
    using namespace q8k16;
    uint64_t dots = 0, outputs = 0, padded = 0, ownership = 0;
    bool regroup_diff = false, layout_diff = false;
    // Vary both the data distribution and the final partial row tile.
    for (int test = 0; test < 12; ++test) {
        const int rows = test % 3 == 0 ? 13 : 16;
        std::vector<int8_t> w(rows * K);
        std::vector<uint8_t> x(COLS * BLOCKS * 36);
        std::vector<float> wd(rows * BLOCKS), xd(COLS * BLOCKS);
        std::vector<uint16_t> wh(rows * BLOCKS);
        for (int r = 0; r < rows; ++r) for (int k = 0; k < K; ++k)
            w[r*K+k] = test == 0 ? int8_t((k+r)%2 ? -128 : 127) : sample();
        for (int r = 0; r < rows; ++r) for (int b = 0; b < BLOCKS; ++b) {
            int i = next() % std::size(hs); wh[r*BLOCKS+b] = hs[i]; wd[r*BLOCKS+b] = fs[i];
        }
        for (int c = 0; c < COLS; ++c) for (int b = 0; b < BLOCKS; ++b) {
            int i = next() % std::size(hs), off = (c*BLOCKS+b)*36;
            x[off] = uint8_t(hs[i]); x[off+1] = uint8_t(hs[i] >> 8);
            x[off+2] = 0xa5; x[off+3] = 0x5a; xd[c*BLOCKS+b] = fs[i];
            for (int k = 0; k < 32; ++k)
                x[off+4+k] = uint8_t(test == 1 ? ((k+c)%2 ? -128 : 127) : sample());
        }
        // Emulate register ownership, reconstructing A/B from PTX fragments.
        int fragment[LANES][4][CHUNKS] = {};
        for (int chunk = 0; chunk < CHUNKS; ++chunk) {
            int8_t aa[16][16] = {}, bb[8][16] = {};
            int ac[16][16] = {}, bc[8][16] = {}, dc[16][8] = {};
            for (int l = 0; l < 32; ++l) {
                for (int reg = 0; reg < 2; ++reg) for (int j = 0; j < 4; ++j) {
                    int r = a_row(l, reg), k = a_k(l, j); ++ac[r][k];
                    if (r < rows) aa[r][k] = w[r*K+chunk*16+k];
                }
                for (int j = 0; j < 4; ++j) {
                    int c = b_col(l), k = b_k(l, j); ++bc[c][k];
                    if (c < COLS) bb[c][k] = int8_t(x[(c*BLOCKS+chunk/2)*36+4+(chunk%2)*16+k]);
                }
            }
            for (auto& row : ac) for (int n : row) require(n == 1, "A ownership");
            for (auto& col : bc) for (int n : col) require(n == 1, "B ownership");
            for (int l = 0; l < 32; ++l) for (int reg = 0; reg < 4; ++reg) {
                int r = d_row(l, reg), c = d_col(l, reg); ++dc[r][c]; ++ownership;
                int dot = 0; for (int k = 0; k < 16; ++k) dot += int(aa[r][k]) * int(bb[c][k]);
                int scalar = 0;
                if (r < rows && c < COLS) for (int k = 0; k < 16; ++k)
                    scalar += int(w[r*K+chunk*16+k]) * int(int8_t(x[(c*BLOCKS+chunk/2)*36+4+(chunk%2)*16+k]));
                require(dot == scalar, "integer dot mismatch"); ++dots;
                if (c >= COLS || r >= rows) { require(dot == 0, "padding not zero"); ++padded; continue; }
                fragment[l][reg][chunk] = dot;
            }
            for (auto& row : dc) for (int n : row) require(n == 1, "D ownership");
        }
        constexpr uint32_t sentinel = 0x7fc12345;
        std::vector<uint32_t> out(COLS*rows+2, sentinel), counts(COLS*rows, 0);
        for (int l = 0; l < LANES; ++l) for (int reg = 0; reg < 4; ++reg) {
            const int r = d_row(l, reg), c = d_col(l, reg);
            if (r >= rows || c >= COLS) continue;
            Tree tree{};
            uint32_t seen = 0;
            for (int rank = 0; rank < LANES; ++rank) {
                const int start = leaf(rank);
                require(0 <= start && start < LANES && !(seen & (1u << start)), "duplicate leaf");
                seen |= 1u << start;
                float sum = 0.f;
                for (int chunk = start; chunk < CHUNKS; chunk += LANES) {
                    const auto* xb = &x[(c*BLOCKS + chunk/2)*36];
                    float scale = from_half(wh[r*BLOCKS+chunk/2]) * from_half(xb[0] | (xb[1] << 8));
                    sum = std::fma(scale, float(fragment[l][reg][chunk]), sum);
                }
                float result = tree.fold(rank, sum);
                if (rank == LANES - 1) {
                    const int idx = c*rows+r;
                    ++counts[idx];
                    out[idx+1] = bits(result);
                }
            }
            require(seen == UINT32_MAX, "incomplete reduction");
        }
        require(out.front() == sentinel && out.back() == sentinel, "output sentinel");
        for (auto n : counts) require(n == 1, "output writer coverage");
        // Independent stock loop: lane c, c+32, c+64, c+96 and XOR tree.
        for (int r = 0; r < rows; ++r) for (int c = 0; c < COLS; ++c) {
            std::array<float,32> a{}, bad{};
            for (int l = 0; l < 32; ++l) {
                for (int chunk = l; chunk < CHUNKS; chunk += 32) {
                    int dot = 0; for (int k = 0; k < 16; ++k)
                        dot += int(w[r*K+chunk*16+k]) * int(int8_t(x[(c*BLOCKS+chunk/2)*36+4+(chunk%2)*16+k]));
                    float scale = wd[r*BLOCKS+chunk/2] * xd[c*BLOCKS+chunk/2];
                    a[l] = std::fma(scale, float(dot), a[l]);
                }
                // Incorrect K32 regrouping changes both summation and lane assignment.
                for (int block = l; block < BLOCKS; block += 32) {
                    int dot = 0; for (int k = 0; k < 32; ++k)
                        dot += int(w[r*K+block*32+k]) * int(int8_t(x[(c*BLOCKS+block)*36+4+k]));
                    float scale = wd[r*BLOCKS+block] * xd[c*BLOCKS+block];
                    bad[l] = std::fma(scale, float(dot), bad[l]);
                }
            }
            float v = reduce(a), incorrect = reduce(bad);
            require(std::isfinite(v) && bits(v) == out[1+c*rows+r], "ordered FP32 mismatch");
            regroup_diff |= bits(v) != bits(incorrect); ++outputs;
        }
        // An interleaved GGUF Q8_0 row is not a packed weight plane.
        std::vector<uint8_t> gguf(BLOCKS*34);
        for (int b = 0; b < BLOCKS; ++b) {
            gguf[b*34] = uint8_t(wh[b]); gguf[b*34+1] = uint8_t(wh[b] >> 8);
            for (int k = 0; k < 32; ++k) gguf[b*34+2+k] = uint8_t(w[b*32+k]);
        }
        for (int k = 0; k < K; ++k) layout_diff |= gguf[k] != uint8_t(w[k]);
    }
    require(regroup_diff, "missing K32 counterexample");
    require(layout_diff, "missing packed/GGUF counterexample");
    std::printf("{\"seed\":%u,\"cases\":12,\"integer_dots\":%llu,\"fragment_outputs\":%llu,"
                "\"padded_zero_dots\":%llu,\"fp32_outputs\":%llu,\"k32_counterexample\":true,"
                "\"gguf_layout_mismatch\":true}\n", 0x7d339a61u, (unsigned long long)dots,
                (unsigned long long)ownership, (unsigned long long)padded, (unsigned long long)outputs);
}
