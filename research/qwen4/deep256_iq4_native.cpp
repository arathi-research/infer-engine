// Offline only. Link this same caller to each CPU archive, one process per ISA.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using namespace strata::kernels::cpu;
    if (argc != 2 || !cpu_avx2_ok() || cpu_vnni_ok() || native_gu_mt_min(23) != 1) return 1;
    const int isa = std::strcmp(argv[1], "vnni") == 0 ? kIq256Vnni : 0;
    if ((iq256_variant() & kIq256Vnni) != isa) return 2;

    constexpr int width = 2048, rows = 512;
    NativeFmt f;
    std::string err;
    if (!native_fmt(23, 20, width, rows, f, err) || f.gu_row != 8 * 136 || f.up_off != rows * f.gu_row) {
        std::fprintf(stderr, "unexpected native IQ4_XS geometry: %s\n", err.c_str());
        return 3;
    }
    std::mt19937 rng(59);
    std::vector<uint8_t> blob(f.bytes);
    for (size_t i = 0; i < f.down_off; i += 136) {
        for (int j = 0; j < 136; ++j) blob[i + j] = rng();
        blob[i + 1] = (blob[i + 1] & 0x80) | 0x0c; // finite signed half, avoid saturating SiLU
        if (i % f.up_off < 272) std::memset(&blob[i + 2], i % f.up_off ? 255 : 0, 6);
    }
    alignas(64) uint8_t q[4][kNativeActBytes];
    const void* act[4];
    std::array<float, 4 * rows> ff, direct;
    float *out[4], *ref[4];
    for (int t = 0; t < 4; ++t) {
        float x[width];
        for (auto& v : x) v = (int(rng() % 65536) - 32768) / 32768.f;
        native_quant_act(f, x, q[t]);
        act[t] = q[t];
        out[t] = ff.data() + t * rows;
        ref[t] = direct.data() + t * rows;
    }
    for (int nt : {1, 4}) {
        ff.fill(NAN);
        direct.fill(NAN);
        native_gu_rows(f, blob.data(), act, nt, out, 0, rows);
        iq256_gu_rows_v(isa, 23, blob.data(), f.gu_row, f.up_off, width, act, nt, ref, 0, rows);
        const int count = nt * rows;
        for (int i = 0; i < count; ++i) if (!std::isfinite(ff[i])) return 4;
        if (std::memcmp(ff.data(), direct.data(), count * sizeof(float))) return 5;
        if (std::fwrite(ff.data(), sizeof(float), count, stdout) != size_t(count)) return 6;
    }
}
