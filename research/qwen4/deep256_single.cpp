// Private K=512, T=1 down projection probe. The three dots are in one AVX2 TU.
#include "strata/quant/act.hpp"
#include "strata/quant/selfcheck.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <system_error>

#include <cpuid.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q = strata::quant;
namespace strata::quant::avx2 {
void dot_q4_K_q8_K_opt(int, float*, const void*, const void*);
void dot_q4_K_q8_K_vnni(int, float*, const void*, const void*);
void dot_q4_K_q8_K_vnni_k512(int, float*, const void*, const void*);
DotFn select_q4_K_q8_K_single(int) noexcept;
}  // namespace strata::quant::avx2

namespace {
namespace avx2 = q::avx2;
constexpr int kBlock = 256, kWidth = 512, kRows = 2048, kExperts = 96;
constexpr size_t kWeightBlock = 144, kActBlock = 292, kRowBytes = 2 * kWeightBlock;
constexpr size_t kMatrixBytes = kRows * kRowBytes, kWorkingSet = kExperts * kMatrixBytes;
constexpr size_t kPrefetchPad = 512;  // stock prefetches up to 3 blocks beyond the last block
constexpr int kSamples = 17, kSyntheticCases = 32, kSyntheticWidths = 4;
constexpr uint32_t kPoison = 0x7f812345;
static_assert(kMatrixBytes == 589824);
using Arms = std::array<q::DotFn, 3>;
using Samples = std::array<std::array<double, 5>, kSamples>;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

template <class T>
T load(const void* ptr) {
    T value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

template <class T>
void store(void* ptr, T value) {
    std::memcpy(ptr, &value, sizeof(value));
}

float fp16(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const unsigned exponent = (h >> 10) & 31, fraction = h & 1023;
    if (!exponent) {
        const float subnormal = std::ldexp(float(fraction), -24);
        return sign ? -subnormal : subnormal;
    }
    const uint32_t bits = sign | ((exponent == 31 ? 255u : exponent + 112) << 23) | (fraction << 13);
    return load<float>(&bits);
}

// Scalar oracle: derive the min sums independently from the signed activation
// bytes, not its stored bsums. Keep the two separate ordered FMA chains.
float oracle(int blocks, const uint8_t* w, const uint8_t* a) {
    float dot[8] = {}, min[4] = {};
    for (int b = 0; b < blocks; ++b, w += kWeightBlock, a += kActBlock) {
        int lanes[8] = {}, mins[4] = {};
        const uint8_t* sc = w + 4;
        for (int j = 0; j < 8; ++j) {
            const int scale = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
            const int minimum = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
            const uint8_t* packed = w + 16 + 32 * (j / 2);
            const uint8_t* activation = a + 4 + 32 * j;
            int sum = 0;
            for (int l = 0; l < 8; ++l) {
                int subtotal = 0;
                for (int i = 4 * l; i < 4 * l + 4; ++i) {
                    const int value = load<int8_t>(activation + i);
                    const int code = (packed[i] >> (4 * (j & 1))) & 15;
                    sum += value;
                    subtotal += value * code;
                }
                lanes[l] += scale * subtotal;
            }
            mins[j / 2] += minimum * sum;
        }
        const float da = load<float>(a);
        const float dw = fp16(load<uint16_t>(w)) * da, dm = fp16(load<uint16_t>(w + 2)) * da;
        for (int l = 0; l < 8; ++l) dot[l] = std::fma(dw, float(lanes[l]), dot[l]);
        for (int l = 0; l < 4; ++l) min[l] = std::fma(dm, float(mins[l]), min[l]);
    }
    return ((dot[0] + dot[4]) + (dot[2] + dot[6])) + ((dot[1] + dot[5]) + (dot[3] + dot[7])) -
           ((min[0] + min[2]) + (min[1] + min[3]));
}

void check_row(const Arms& arms, int n, const uint8_t* w, const uint8_t* a, float expected) {
    if (!std::isfinite(expected)) fail("nonfinite oracle row");
    for (auto fn : arms) {
        float out[3];
        for (float& x : out) store(&x, kPoison);
        fn(n, out + 1, w, a);
        if (load<uint32_t>(out) != kPoison || load<uint32_t>(out + 2) != kPoison)
            fail("row output guard changed");
        if (load<uint32_t>(out + 1) != load<uint32_t>(&expected)) fail("row dot parity mismatch");
    }
}

void pack_scales(uint8_t* sc, const uint8_t (&scale)[8], const uint8_t (&min)[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = scale[j] | ((scale[j + 4] >> 4) << 6);
        sc[j + 4] = min[j] | ((min[j + 4] >> 4) << 6);
        sc[j + 8] = (scale[j + 4] & 15) | ((min[j + 4] & 15) << 4);
    }
}

void check_synthetic(const Arms& arms) {
    std::mt19937 rng(17301);
    uint8_t wb[kSyntheticWidths * kWeightBlock + kPrefetchPad + 1] = {};
    uint8_t ab[kSyntheticWidths * kActBlock + 1] = {};
    // Deliberately exercise unaligned packed inputs as well as native rows.
    for (int blocks = 1; blocks <= kSyntheticWidths; ++blocks) {
        const int n = blocks * kBlock;
        const Arms selected = {arms[0], arms[1], avx2::select_q4_K_q8_K_single(n)};
        if (selected[2] != (n == kWidth ? arms[2] : arms[1])) fail("width fallback mismatch");
        for (int test = 0; test < kSyntheticCases; ++test) {
            for (int b = 0; b < blocks; ++b) {
                auto* w = wb + 1 + b * kWeightBlock;
                auto* a = ab + 1 + b * kActBlock;
                store(w, uint16_t(test == 3 ? 0x8000 : (b & 1) ? 0x3123 : 0x3c01));
                store(w + 2, uint16_t(test == 3 ? 0 : (b & 1) ? 0x3037 : 0x3803));
                uint8_t scales[8], mins[8];
                for (int j = 0; j < 8; ++j) {
                    scales[j] = test < 3 ? 63 : rng() & 63;
                    mins[j] = (7 + 9 * j + b + test) & 63;
                }
                pack_scales(w + 4, scales, mins);
                for (int i = 16; i < int(kWeightBlock); ++i) w[i] = test < 3 ? 255 : uint8_t(rng());

                const float d = test == 4 ? (b & 1 ? -0.0f : 0.0f) : (b & 1 ? -0.03153f : 0.12531f);
                store(a, d);
                for (int j = 0; j < 16; ++j) {
                    int sum = 0;
                    for (int i = 0; i < 16; ++i) {
                        int v = int(rng() & 255) - 128;
                        if (test == 0) v = -128;
                        if (test == 1) v = 127;
                        if (test == 2) v = (i & 1) ? -127 : 127;
                        if (test == 4) v = 0;
                        store(a + 4 + 16 * j + i, int8_t(v));
                        sum += v;
                    }
                    store(a + 260 + 2 * j, int16_t(sum));
                }
            }
            check_row(selected, n, wb + 1, ab + 1, oracle(blocks, wb + 1, ab + 1));
        }
    }
}

void pin(int core) {
    cpu_set_t requested, got;
    CPU_ZERO(&requested);
    CPU_SET(core, &requested);
    if (sched_setaffinity(0, sizeof(requested), &requested) ||
        sched_getaffinity(0, sizeof(got), &got) || !CPU_EQUAL(&got, &requested) || sched_getcpu() != core)
        fail("core pin failed");
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid_count(0x1a, 0, &eax, &ebx, &ecx, &edx) ||
        (eax >> 24) != (core == 0 ? 0x40u : 0x20u)) fail("wrong hybrid core type");
}

uint64_t last_level_cache() {
    for (unsigned index = 0; index < 32; ++index) {
        unsigned eax, ebx, ecx, edx;
        if (!__get_cpuid_count(4, index, &eax, &ebx, &ecx, &edx) || !(eax & 31)) break;
        if ((eax & 31) == 3 && ((eax >> 5) & 7) == 3) {
            return uint64_t((ebx >> 22) + 1) * (((ebx >> 12) & 1023) + 1) * ((ebx & 4095) + 1) *
                   (uint64_t(ecx) + 1);
        }
    }
    return 0;
}

Arms select_arms() {
    const auto& caps = q::caps();
    if (!caps.avx2 || !caps.avx_vnni) fail("AVX2 and AVX-VNNI required");
    const auto* stock = q::checked_dot_kernel(q::Type::Q4_K, q::default_arith());
    if (!stock || stock->act != q::Type::Q8_K || stock->fn != avx2::dot_q4_K_q8_K_opt)
        fail("stock one-row dispatch mismatch");
    const Arms arms = {stock->fn, avx2::select_q4_K_q8_K_single(kBlock), avx2::select_q4_K_q8_K_single(kWidth)};
    if (arms[1] != avx2::dot_q4_K_q8_K_vnni || arms[2] != avx2::dot_q4_K_q8_K_vnni_k512)
        fail("VNNI one-row dispatch mismatch");
    // Exercise the same selector's stock fallback without running VNNI on an
    // unsupported CPU. This is confined to this process and outside all samples.
    const char* old = std::getenv("STRATA_NO_AVXVNNI");
    std::unique_ptr<char, decltype(&std::free)> saved(old ? ::strdup(old) : nullptr, std::free);
    if ((old && !saved) || setenv("STRATA_NO_AVXVNNI", "1", 1) ||
        avx2::select_q4_K_q8_K_single(kWidth) != arms[0] || avx2::select_q4_K_q8_K_single(kBlock) != arms[0] ||
        (saved ? setenv("STRATA_NO_AVXVNNI", saved.get(), 1) : unsetenv("STRATA_NO_AVXVNNI")))
        fail("disabled VNNI fallback mismatch");
    if (setenv("STRATA_FORCE_ISA", "avx2", 1) || avx2::select_q4_K_q8_K_single(kWidth) != arms[0] ||
        unsetenv("STRATA_FORCE_ISA") || avx2::select_q4_K_q8_K_single(kWidth) != arms[2])
        fail("forced AVX2 fallback mismatch");
    return arms;
}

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

void make_activation(uint8_t* a) {
    std::mt19937 rng(173);
    std::array<float, kWidth> input;
    for (int i = 0; i < kWidth; ++i)
        input[i] = float(int(rng() & 65535) - 32768) * (i < kBlock ? 0x1p-15f : 0x1p-16f);
    q::quantize_q8_K_ref(input.data(), a, kWidth);
    for (int b = 0; b < 2; ++b, a += kActBlock) {
        const float scale = load<float>(a);
        if (!std::isfinite(scale) || scale == 0) fail("invalid seeded activation scale");
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += load<int8_t>(a + 4 + 16 * j + i);
            if (sum != load<int16_t>(a + 260 + 2 * j)) fail("invalid seeded activation sums");
        }
    }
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
