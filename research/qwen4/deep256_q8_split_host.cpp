#include "deep256_q8_split.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace q8k16;
[[noreturn]] void fail(const char* s) { std::fprintf(stderr, "%s\n", s); std::exit(1); }
void check(bool b, const char* s) { if (!b) fail(s); }
uint32_t state = 0x7d339a61u;
uint32_t random32() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
float add(float a, float b) { volatile float v = a + b; return v; }
float mul(float a, float b) { volatile float v = a * b; return v; }
uint32_t bits(float a) { return std::bit_cast<uint32_t>(a); }
constexpr float scales[] = {1.f, -1.f, .5f, -.25f, 1365.f/4096.f, 0.f, 2.f, 0x1p-24f, 65504.f, -0.f};
float tree(std::array<float, 32> v) {
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < step; ++i) v[i] = add(v[i], v[i + step]);
    return v[0];
}
}
int main() {
    uint64_t dots = 0, fragment = 0, padded = 0, outputs = 0, partials = 0;
    int full = 0, tail = 0, tail13 = 0, extremes = 0, scale_cases = 0;
    bool wrong_join = false;
    constexpr uint32_t guard = 0x7fc12345u;
    for (int test = 0; test < 12; ++test) {
        const int rows = test % 3 == 0 ? 13 : test % 3 == 1 ? 16 : 19;
        full += rows == 16; tail += rows != 16; tail13 += rows == 13;
        extremes += test < 2; ++scale_cases;
        std::vector<int8_t> w(size_t(rows) * K), x(size_t(COLS) * K);
        std::vector<float> wd(size_t(rows) * BLOCKS), xd(size_t(COLS) * BLOCKS);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = test == 0 ? int8_t(-128) : test == 1 ? int8_t(127) : int8_t(int(random32() % 256) - 128);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = test == 0 ? int8_t(-128) : test == 1 ? int8_t(127) : int8_t(int(random32() % 256) - 128);
        for (auto& s : wd) s = scales[random32() % std::size(scales)];
        for (auto& s : xd) s = scales[random32() % std::size(scales)];
        // The scalar reference keeps flat unpacked inputs. Exercise the
        // producer's separate half plane and 36-byte activation ABI as well.
        std::vector<uint16_t> d(wd.size());
        for (size_t i = 0; i < wd.size(); ++i) d[i] = std::bit_cast<uint16_t>(_Float16(wd[i]));
        std::vector<uint8_t> packed(COLS * BLOCKS * 36);
        for (int c = 0; c < COLS; ++c) for (int b = 0; b < BLOCKS; ++b) {
            const int pos = (c * BLOCKS + b) * 36;
            const auto h = std::bit_cast<uint16_t>(_Float16(xd[c * BLOCKS + b]));
            packed[pos] = uint8_t(h);
            packed[pos + 1] = uint8_t(h >> 8);
            packed[pos + 2] = 0xa5;
            packed[pos + 3] = 0x5a;
            for (int k = 0; k < 32; ++k) packed[pos + 4 + k] = uint8_t(x[c * K + 32 * b + k]);
        }
        const size_t n = size_t(COLS) * rows;
        std::vector<uint32_t> scratch(4*n + 2, guard), out(n + 2, guard);
        std::vector<unsigned> sw(4*n), ow(n);
        for (int tile = 0; tile < (rows + 15)/16; ++tile) {
            // Reconstruct the MMA inputs from lane fragments, then verify every
            // result against a separately indexed scalar 16-byte dot.
            int fragments[LANES][4][CHUNKS]{};
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
                int a[16][16] = {}, b[8][16] = {};
                for (int lane = 0; lane < LANES; ++lane) for (int z = 0; z < 4; ++z) {
                    for (int reg = 0; reg < 2; ++reg) {
                        int r = tile*16 + a_row(lane, reg);
                        a[a_row(lane, reg)][a_k(lane, z)] = r < rows ? w[size_t(r)*K + chunk*16 + a_k(lane,z)] : 0;
                    }
                    int c = b_col(lane), k = b_k(lane,z);
                    b[c][k] = c < COLS ? int8_t(packed[q8split::x_quant(c, chunk) + k]) : 0;
                }
                for (int lane = 0; lane < LANES; ++lane) for (int reg = 0; reg < 4; ++reg) {
                    int r = d_row(lane,reg), c = d_col(lane,reg), real = tile*16+r;
                    int f = 0, scalar = 0;
                    for (int k = 0; k < 16; ++k) {
                        f += a[r][k] * b[c][k];
                        if (real < rows && c < COLS) scalar += int(w[size_t(real)*K + chunk*16+k]) * int(x[size_t(c)*K + chunk*16+k]);
                    }
                    check(f == scalar, "fragment dot mismatch"); ++dots; ++fragment;
                    fragments[lane][reg][chunk] = f;
                    if (real >= rows || c >= COLS) { check(f == 0, "padding"); ++padded; }
                }
            }
            for (int lane = 0; lane < LANES; ++lane) for (int reg = 0; reg < 4; ++reg) {
                int row = tile*16 + d_row(lane,reg), c = d_col(lane,reg);
                if (row >= rows || c >= COLS) continue;
                for (int split = 0; split < 4; ++split) {
                    float pairs[4];
                    for (int warp = 0; warp < 4; ++warp) {
                        float leaves[2];
                        for (int j = 0; j < 2; ++j) {
                            const int leaf_index = leaf(q8split::rank(split, warp, j));
                            float v = 0.f;
                            for (int i = 0; i < 4; ++i) {
                                const int chunk = leaf_index + i*32;
                                const auto* xb = &packed[q8split::x_block(c, chunk)];
                                const auto h = uint16_t(xb[0] | (xb[1] << 8));
                                const float dw = float(std::bit_cast<_Float16>(d[row*BLOCKS + chunk/2]));
                                const float scale = mul(dw, float(std::bit_cast<_Float16>(h)));
                                v = std::fma(scale, float(fragments[lane][reg][chunk]), v);
                            }
                            leaves[j] = v;
                        }
                        pairs[warp] = add(leaves[0], leaves[1]);
                    }
                    float v = q8split::fold4(pairs[0], pairs[1], pairs[2], pairs[3]);
                    size_t idx = q8split::index(split, c, row, rows);
                    check(++sw[idx] == 1, "partial multiple writers"); scratch[idx+1] = bits(v); ++partials;
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            float p[4];
            for (int s = 0; s < 4; ++s) { check(sw[size_t(s)*n+i] == 1, "partial missing"); p[s] = std::bit_cast<float>(scratch[size_t(s)*n+i+1]); }
            float v = q8split::fold4(p[0], p[1], p[2], p[3]);
            check(++ow[i] == 1, "join multiple writers"); out[i+1] = bits(v);
            int c = int(i / rows), row = int(i % rows);
            std::array<float, 32> lanes{};
            for (int l = 0; l < 32; ++l) for (int z = 0; z < 4; ++z) {
                int chunk = l + 32*z, dot = 0;
                for (int k = 0; k < 16; ++k) dot += int(w[size_t(row)*K+16*chunk+k])*int(x[size_t(c)*K+16*chunk+k]);
                lanes[l] = std::fma(mul(wd[size_t(row)*BLOCKS+chunk/2],xd[size_t(c)*BLOCKS+chunk/2]),float(dot),lanes[l]);
            }
            check(std::isfinite(v) && bits(v) == bits(tree(lanes)), "FP32 XOR tree mismatch"); ++outputs;
            wrong_join |= bits(v) != bits(add(add(add(p[0],p[1]),p[2]),p[3]));
        }
        for (unsigned count : ow) check(count == 1, "join missing");
        check(scratch.front() == guard && scratch.back() == guard && out.front() == guard && out.back() == guard, "guard changed");
    }
    check(wrong_join, "wrong join not rejected");
    std::printf("{\"cases\":12,\"full_cases\":%d,\"tail_cases\":%d,\"tail_13_cases\":%d,\"signed_extreme_cases\":%d,\"scale_cases\":%d,\"integer_dots\":%llu,\"fragment_outputs\":%llu,\"padded_zero_dots\":%llu,\"fp32_outputs\":%llu,\"single_write_partials\":%llu,\"single_write_outputs\":%llu,\"guard_cases\":12,\"wrong_join_rejected\":1}\n", full, tail, tail13, extremes, scale_cases, (unsigned long long)dots, (unsigned long long)fragment, (unsigned long long)padded, (unsigned long long)outputs, (unsigned long long)partials, (unsigned long long)outputs);
}
