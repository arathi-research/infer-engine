// Epoch 57: one 512-row gate matrix, streamed from stdin, never persisted.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void iq4_rows(bool candidate, bool vnni, int nt, const unsigned char* weights,
                         const block_q8_K* activations, float* results, int rows);

constexpr int rows = 512, blocks = 2048 / QK_K, repeats = 16;
constexpr size_t matrix = rows * blocks * sizeof(block_iq4_xs);
static_assert(matrix == 557056);

int main(int argc, char** argv) {
    const bool time = argc == 2 && !std::strcmp(argv[1], "--time");
    if (argc != 1 && !time) return 2;
    // Leave room for the native prefetch at +2048 and +2112, including on the last row.
    std::vector<unsigned char> weights(matrix + 2176);
    std::array<block_q8_K, blocks * 4> act{};
    std::array<float, rows * 4> reference, output;
    std::mt19937 rng(57);
    for (auto& block : act) {
        block.d = float(1 + rng() % 128) / 4096;
        for (auto& q : block.qs) q = int(rng() % 256) - 128;
    }
    for (int real : {0, 1}) {
        if (real) {
            if (std::fread(weights.data(), 1, matrix, stdin) != matrix) return 3;
        } else {
            for (size_t i = 0; i < matrix; i += sizeof(block_iq4_xs)) {
                // Finite signed half scales; exercise both extreme 6-bit subscales.
                weights[i] = rng();
                weights[i+1] = (i & 8 ? 0x80 : 0) | 0x24;
                for (int j = 2; j < 136; ++j) weights[i+j] = rng();
                if (i < 272) std::memset(&weights[i+2], i ? 255 : 0, 6);
            }
        }
        for (int nt : {1, 4}) {
            reference.fill(NAN);
            iq4_rows(false, false, nt, weights.data(), act.data(), reference.data(), rows);
            for (bool vnni : {false, true}) {
                auto run = [&](bool candidate) {
                    iq4_rows(candidate, vnni, nt, weights.data(), act.data(), output.data(), rows);
                };
                for (bool candidate : {false, true}) {
                    output.fill(NAN);
                    run(candidate);
                    for (int i = 0; i < rows * nt; ++i) {
                        if (!std::isfinite(output[i]) || std::memcmp(&output[i], &reference[i], sizeof(float))) {
                            std::fprintf(stderr, "parity failure real=%d nt=%d vnni=%d candidate=%d index=%d\n",
                                         real, nt, vnni, candidate, i);
                            return 4;
                        }
                    }
                }
                if (!real || !time) continue;
                using clock = std::chrono::steady_clock;
                auto measure = [&](bool candidate) {
                    run(candidate);
                    const auto begin = clock::now();
                    for (int j = 0; j < repeats; ++j) run(candidate);
                    const auto elapsed = std::chrono::duration<double, std::nano>(clock::now() - begin);
                    return elapsed.count() / (rows * repeats);
                };
                for (int pair = 0; pair < 17; ++pair) {
                    const double a1 = measure(false);
                    const double b = measure(true);
                    const double a2 = measure(false);
                    std::printf("%d %d %.6f %.6f %.6f\n", vnni, nt, a1, b, a2);
                }
            }
        }
    }
}
