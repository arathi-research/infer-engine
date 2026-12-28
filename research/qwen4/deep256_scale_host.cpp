#include "deep256_scale_oracle.hpp"

#include <bit>
#include <cfenv>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace {
using namespace q8scale;

void need(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

// Model the producer in its ABI order, with scalar signed 4-byte fragments
// instead of MMA. The oracle separately accumulates natural DP4A lanes.
void split_model(const Inputs& f, Frame& p) {
    for (int split = 0; split < SPLITS; ++split) {
        for (int c = 0; c < T; ++c) {
            for (int row = 0; row < f.n; ++row) {
                const auto* w = f.qs() + size_t(row) * K;
                const auto* d = f.scales() + size_t(row) * BLOCKS * 2;
                float pair[4];
                for (int warp = 0; warp < 4; ++warp) {
                    float total[2]{};
                    for (int j = 0; j < 2; ++j) {
                        const int first = q8k16::leaf(q8split::rank(split, warp, j));
                        for (int chunk = first; chunk < K / 16; chunk += q8k16::LANES) {
                            const auto* x = f.x() + q8split::x_quant(c, chunk);
                            int dot = 0;
                            for (int piece = 0; piece < 4; ++piece) {
                                for (int b = 0; b < 4; ++b) {
                                    const int offset = 4 * piece + b;
                                    const int wi = int(w[chunk * 16 + offset] ^ 128) - 128;
                                    const int xi = int(x[offset] ^ 128) - 128;
                                    dot += wi * xi;
                                }
                            }
                            const float a = binary16(le16(d + (chunk & ~1)));
                            // Model the one native little-endian halfword load. The
                            // independent reference assembles its value byte by byte.
                            static_assert(std::endian::native == std::endian::little);
                            uint16_t scale;
                            std::memcpy(&scale, f.x() + q8split::x_block(c, chunk), sizeof(scale));
                            const float b = binary16(scale);
                            total[j] = std::fma(mul(a, b), float(dot), total[j]);
                        }
                    }
                    pair[warp] = add(total[0], total[1]);
                }
                p.data()[q8split::index(split, c, row, f.n)] =
                    bits(q8split::fold4(pair[0], pair[1], pair[2], pair[3]));
            }
        }
    }
}

void join_model(const Frame& p, Frame& y) {
    for (size_t i = 0; i < y.cells; ++i) {
        const auto* a = p.data() + i;
        y.data()[i] = bits(q8split::fold4(from_bits(a[0]), from_bits(a[y.cells]),
                                        from_bits(a[2 * y.cells]), from_bits(a[3 * y.cells])));
    }
}

size_t check_alignment(const Inputs& f) {
    size_t count = 0;
    for (int c = 0; c < T; ++c) {
        for (int chunk = 0; chunk < K / 16; ++chunk) {
            const size_t off = size_t(q8split::x_block(c, chunk));
            const size_t want = (size_t(c) * BLOCKS + chunk / 2) * X_BLOCK;
            need(off == want && off + X_BLOCK <= X_BYTES, "incorrect activation scale offset");
            need((reinterpret_cast<uintptr_t>(f.x() + off) & 3) == 0, "misaligned activation scale");
            need(size_t(q8split::x_quant(c, chunk)) == off + 4 + 16 * (chunk % 2),
                 "incorrect activation quant offset");
            ++count;
        }
    }
    return count;
}

void check_exact_cases(const Inputs& f, const Result& ref) {
    need(bits(binary16(0x0000)) == 0 && bits(binary16(0x8000)) == 0x80000000u &&
         bits(binary16(0x0001)) == bits(0x1p-24f) && bits(binary16(0x8001)) == bits(-0x1p-24f) &&
         binary16(0x7bff) == 65504.f && binary16(0xfbff) == -65504.f, "incorrect half extrema");
    // Row and column zero: (-128)*(-128)*2048*65504^2. The
    // subtrees each hold one quarter. These values are exactly representable.
    need(ref.output[0] == bits(0x1.ff8008p+56f), "incorrect extreme dot");
    for (int s = 0; s < SPLITS; ++s)
        need(ref.partial[s * f.cells()] == bits(0x1.ff8008p+54f), "incorrect extreme partial");
    need(ref.output[4 * f.n + 4] == 0, "incorrect exact cancellation");
    for (int c = 0; c < T; ++c)
        need(ref.output[c * f.n + 2] == 0 && ref.output[c * f.n + 5] == 0, "incorrect zero-scale row");
    for (int r = 0; r < f.n; ++r)
        need(ref.output[2 * f.n + r] == 0, "incorrect zero-scale column");
}

void run_shape(std::ostream& out, int n) {
    const Inputs f(n);
    const auto inputs = input_hash(f);
    const size_t alignment_checks = check_alignment(f);
    const auto ref = reference(f);
    check_exact_cases(f, ref);
    size_t output_corruptions = 0, partial_corruptions = 0, guard_corruptions = 0;
    for (uint8_t poison : POISONS) {
        Frame p(ref.partial.size(), poison), y(ref.output.size(), poison);
        split_model(f, p);
        join_model(p, y);
        need(!mismatches(y.data(), ref.output.data(), y.cells), "host output parity mismatch");
        need(!mismatches(p.data(), ref.partial.data(), p.cells), "host partial parity mismatch");
        need(y.guards() && p.guards() && f.guards(), "host guard corruption");
        need(input_hash(f).value == inputs.value, "host input corruption");

        // Distinguish opposite zero signs in an output, and a missed write
        // (poison left behind) at the far end of the last scratch plane.
        const size_t zero = size_t(2) * n;
        y.data()[zero] ^= 0x80000000u;
        need(mismatches(y.data(), ref.output.data(), y.cells) == 1, "missed signed zero corruption");
        ++output_corruptions;
        p.data()[p.cells - 1] = p.poison;
        need(mismatches(p.data(), ref.partial.data(), p.cells) == 1, "missed partial corruption");
        ++partial_corruptions;
        p.words.back() ^= 1;
        y.words.front() ^= 1;
        need(!p.guards() && !y.guards(), "missed guard corruption");
        guard_corruptions += 2;
    }
    out << '{';
    json_shape(out, f, inputs, ref);
    out << ",\"alignment_checks\":" << alignment_checks
        << ",\"checked_output_cells\":" << POISONS.size() * ref.output.size()
        << ",\"checked_partial_cells\":" << POISONS.size() * ref.partial.size()
        << ",\"output_corruptions_rejected\":" << output_corruptions
        << ",\"partial_corruptions_rejected\":" << partial_corruptions
        << ",\"guard_corruptions_rejected\":" << guard_corruptions << '}';
}
}

int main() {
    try {
        need(std::fegetround() == FE_TONEAREST, "round-to-nearest required");
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << '{';
        json_prefix(out);
        out << ",\"parity\":true,\"shapes\":[";
        for (size_t i = 0; i < SHAPES.size(); ++i) {
            if (i) out << ',';
            run_shape(out, SHAPES[i]);
        }
        std::cout << out.str() << "]}\n";
    } catch (const std::exception& e) {
        std::cerr << "scale host: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
