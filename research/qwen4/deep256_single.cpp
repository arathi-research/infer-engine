#include "deep256_single_common.hpp"

namespace {
using Samples = std::array<std::array<double, 5>, kSamples>;

std::unique_ptr<uint8_t[]> read_weights(const char* file, const char* offset_text) {
    const char* end = offset_text + std::strlen(offset_text);
    uint64_t offset = 0;
    const auto parsed = std::from_chars(offset_text, end, offset);
    if (parsed.ec != std::errc{} || parsed.ptr != end) fail("invalid down offset");
    const int fd = open(file, O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("pack open failed");
    struct stat status {};
    if (fstat(fd, &status) || !S_ISREG(status.st_mode) || status.st_size < 0 ||
        offset > uint64_t(status.st_size) || kWorkingSet > uint64_t(status.st_size) - offset)
        fail("down range missing from pack");
    std::unique_ptr<uint8_t[]> weights(new uint8_t[kWorkingSet + kPrefetchPad]);
    for (size_t read = 0; read < kWorkingSet;) {
        const auto n = pread(fd, weights.get() + read, kWorkingSet - read, off_t(offset + read));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) fail("down range read failed");
        read += size_t(n);
    }
    if (close(fd)) fail("pack close failed");
    return weights;
}

std::array<uint32_t, 2> check_real(const Arms& arms, const uint8_t* w, const uint8_t* a) {
    std::array<uint32_t, 2> last{};
    for (int e = 0; e < kExperts; ++e) {
        bool nonzero = false;
        for (int r = 0; r < kRows; ++r, w += kRowBytes) {
            const float expected = oracle(2, w, a);
            check_row(arms, kWidth, w, a, expected);
            nonzero |= expected != 0;
            if (r == kRows - 1 && (e == 0 || e == kExperts - 1)) last[e != 0] = load<uint32_t>(&expected);
        }
        if (!nonzero) fail("all-zero down matrix output");
    }
    return last;
}

void run_rows(q::DotFn fn, const uint8_t* weights, const uint8_t* act, float* out, bool rotating) {
    const size_t stride = rotating ? kMatrixBytes : 0;
    for (int e = 0; e < kExperts; ++e) {
        const auto* w = weights + e * stride;
        for (int r = 0; r < kRows; ++r) fn(kWidth, out + r, w + r * kRowBytes, act);
        // Observe the whole scratch row vector before it is overwritten by
        // the next expert, without introducing timed checksum instructions.
        asm volatile("" : : "r"(out) : "memory");
    }
}

Samples measure_case(const Arms& arms, const uint8_t* w, const uint8_t* a, bool rotating, uint32_t final_bits) {
    alignas(64) float out[kRows + 2];
    store(out, kPoison);
    store(out + kRows + 1, kPoison);
    const auto verify = [&] {
        if (load<uint32_t>(out) != kPoison || load<uint32_t>(out + kRows + 1) != kPoison ||
            load<uint32_t>(out + kRows) != final_bits) fail("sample output mismatch");
    };
    for (auto fn : arms) {
        store(out + kRows, kPoison);
        run_rows(fn, w, a, out + 1, rotating);
        verify();
    }
    const std::array<q::DotFn, 5> order = {arms[0], arms[1], arms[2], arms[1], arms[0]};
    Samples values{};
    using Clock = std::chrono::steady_clock;
    for (auto& bracket : values) {
        for (size_t arm = 0; arm < order.size(); ++arm) {
            store(out + kRows, kPoison);
            const auto start = Clock::now();
            run_rows(order[arm], w, a, out + 1, rotating);
            const auto stop = Clock::now();
            verify();
            const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / (kRows * kExperts);
            if (!std::isfinite(ns) || ns <= 0) fail("invalid sample duration");
            bracket[arm] = ns;
        }
    }
    return values;
}

void emit(const Samples& values, bool timing) {
    std::printf("[");
    if (timing) {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& x = values[i];
            std::printf("%s[%.17g,%.17g,%.17g,%.17g,%.17g]", i ? "," : "", x[0], x[1], x[2], x[3], x[4]);
        }
    }
    std::printf("]");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "measure")) ||
        (std::strcmp(argv[4], "0") && std::strcmp(argv[4], "16")))
        fail("usage: probe check|measure pack_file down_offset core (0 or 16)");
    const bool timing = !std::strcmp(argv[1], "measure");
    const int core = !std::strcmp(argv[4], "0") ? 0 : 16;
    pin(core);
    const uint64_t llc = last_level_cache();
    if (llc <= kMatrixBytes || llc >= kWorkingSet) fail("unexpected cache geometry");
    const auto arms = select_arms();
    check_synthetic(arms);
    const auto weights = read_weights(argv[2], argv[3]);
    alignas(64) uint8_t act[2 * kActBlock] = {};
    make_activation(act);
    const auto final_bits = check_real(arms, weights.get(), act);
    Samples warm{}, rotating{};
    if (timing) {
        warm = measure_case(arms, weights.get(), act, false, final_bits[0]);
        rotating = measure_case(arms, weights.get(), act, true, final_bits[1]);
    }
    std::printf("{\"core\":%d,\"kind\":\"%c\",\"checked_rows\":%d,\"parity\":true,"
                "\"synthetic_rows\":%d,\"nonzero_matrices\":%d,\"working_set_bytes\":%zu,\"llc_bytes\":%llu,\"warm\":",
                core, core == 0 ? 'P' : 'E', kRows * kExperts, kSyntheticCases * kSyntheticWidths, kExperts,
                kWorkingSet, static_cast<unsigned long long>(llc));
    emit(warm, timing);
    std::printf(",\"rotating\":");
    emit(rotating, timing);
    std::puts("}");
    if (std::fflush(stdout)) fail("JSON write failed");
}
