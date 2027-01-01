// c++ -std=c++17 -O3 -ffp-contract=off avx_probe.cpp -o probe (no -march=native)
// objdump -d -Mintel --disassemble=dot_avx2 probe   # vpmaddwd + vpaddd
// Repeat for dot_vnni: look for VEX (c4 prefix) vpdpwssd ymm, not saturating.
// Standalone b13559 ggml_vec_dot_q4_K_q8_K AVX2 arithmetic, not ggml dispatch.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#define X86_DOT 1
#endif

#if defined(X86_DOT) && defined(__linux__)
#include <charconv>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define REAL_DOT 1
#endif

struct Q4 {
    uint16_t d, dmin;
    uint8_t scales[12], qs[128];
};
struct Q8 {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(Q4) == 144 && sizeof(Q8) == 292);
using Dot = float (*)(const Q4 *, const Q8 *, int);

// Fixtures use positive normal halves. Decode without the vector path's F16C.
static float half_value(uint16_t h) {
    return std::ldexp(float(1024 + (h & 1023)), (h >> 10) - 25);
}

static float scalar(const Q4 *x, const Q8 *y, int n) {
    float a[8] = {}, m[4] = {};
    for (int i = 0; i < n; ++i) {
        int dots[8] = {}, mins[4] = {};
        const auto *s = x[i].scales;
        for (int g = 0; g < 8; ++g) {
            int sc = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
            int mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
            for (int j = 0; j < 32; ++j) {
                int q = (x[i].qs[32*(g/2)+j] >> (4*(g%2))) & 15;
                int v = y[i].qs[32*g+j];
                dots[j/4] += q * v * sc;
                mins[g/2] += v * mn; // independent of bsums
            }
        }
        for (int j = 0; j < 8; ++j)
            a[j] = std::fma(y[i].d * half_value(x[i].d), float(dots[j]), a[j]);
        for (int j = 0; j < 4; ++j)
            m[j] = std::fma(-y[i].d * half_value(x[i].dmin), float(mins[j]), m[j]);
    }
    for (int j = 0; j < 4; ++j) a[j] += a[j+4];
    return ((a[0]+a[2])+(a[1]+a[3])) + ((m[0]+m[2])+(m[1]+m[3]));
}

#ifdef X86_DOT
#define ISA __attribute__((target("avx2,fma,f16c")))
static ISA inline __m256i load(const void *p) {
    return _mm256_loadu_si256(static_cast<const __m256i *>(p));
}
static ISA inline float reduce4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
}

template<bool vnni>
static ISA __attribute__((always_inline)) inline float kernel(const Q4 *x, const Q8 *y, int n) {
    __m256 a = _mm256_setzero_ps();
    __m128 m = _mm_setzero_ps();
    const auto mask = _mm256_set1_epi8(15);
    for (int i = 0; i < n; ++i) {
        uint32_t t[4];
        std::memcpy(t, x[i].scales, 12);
        t[3] = ((t[2] >> 4) & 0x0f0f0f0f) | ((t[1] >> 2) & 0x30303030);
        t[2] = (t[2] & 0x0f0f0f0f) | ((t[0] >> 2) & 0x30303030);
        auto sm = _mm256_cvtepu8_epi16(_mm_set_epi32(t[3], t[1] & 0x3f3f3f3f,
                                                       t[2], t[0] & 0x3f3f3f3f));
        auto sums = load(y[i].bsums);
        auto pairs = _mm_hadd_epi16(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
        auto prod = _mm_madd_epi16(_mm256_extracti128_si256(sm, 1), pairs);
        m = _mm_fmadd_ps(_mm_set1_ps(-y[i].d * _cvtsh_ss(x[i].dmin)), _mm_cvtepi32_ps(prod), m);
        auto scales = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(sm));
        auto sum = _mm256_setzero_si256();
        auto high = sum;
        for (int j = 0; j < 4; ++j) {
            auto sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + j*0x0404));
            auto sh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0302 + j*0x0404));
            auto q = load(x[i].qs + 32*j);
            auto lo = _mm256_maddubs_epi16(_mm256_and_si256(q, mask), load(y[i].qs + 64*j));
            auto hi = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask),
                                            load(y[i].qs + 64*j + 32));
            // Pair <= 3840 in magnitude; full lane <= 32*15*128*63. Two independent chains.
            if constexpr (vnni) {
                // Keep both builds on identical compiler targets; only these instructions need AVX-VNNI.
                asm("%{vex%} vpdpwssd %2, %1, %0" : "+x"(sum) : "x"(sl), "x"(lo));
                asm("%{vex%} vpdpwssd %2, %1, %0" : "+x"(high) : "x"(sh), "x"(hi));
            } else {
                sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_madd_epi16(sl, lo),
                                                               _mm256_madd_epi16(sh, hi)));
            }
        }
        if constexpr (vnni) sum = _mm256_add_epi32(sum, high);
        a = _mm256_fmadd_ps(_mm256_set1_ps(y[i].d * _cvtsh_ss(x[i].d)), _mm256_cvtepi32_ps(sum), a);
    }
    return reduce4(_mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1))) + reduce4(m);
}
extern "C" ISA __attribute__((noinline)) float dot_avx2(const Q4 *x, const Q8 *y, int n) {
    return kernel<false>(x, y, n);
}
extern "C" ISA __attribute__((noinline)) float dot_vnni(const Q4 *x, const Q8 *y, int n) {
    return kernel<true>(x, y, n);
}
#endif

static uint32_t seed = 173;
static uint32_t next_word() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static void fill(Q4 &x) {
    x.d = 0x1800 + next_word()%4096;
    x.dmin = 0x2000 + next_word()%4096;
    for (auto &v : x.scales) v = next_word();
    for (auto &v : x.qs) v = next_word();
}
static void fill(Q8 &y, int extreme = 0) {
    y.d = float(int(next_word()%2001)-1000) / 30001.f;
    for (int i = 0; i < 16; ++i) {
        int sum = 0;
        for (int j = 0; j < 16; ++j) {
            int v = extreme ? extreme : int(next_word()%256)-128;
            y.qs[i*16+j] = v;
            sum += v;
        }
        y.bsums[i] = sum;
    }
}

// Muse Glimmer 1.5 30B text_config: synthetic FFN expansion, one input vector.
constexpr int blocks = 6656/256, rows = 19968, warm = 128;
static bool check(Dot base, Dot trial, float (&edges)[2]) {
    Q4 x[blocks];
    Q8 y[blocks];
    for (int c = 0; c < 64; ++c) {
        int n = c < 2 ? 1 : blocks;
        for (int i = 0; i < n; ++i) {
            fill(x[i]);
            fill(y[i], c < 4 ? (c%2 ? 127 : -128) : 0);
            if (c < 2) {
                std::memset(x[i].qs, 255, sizeof x[i].qs);
                std::memset(x[i].scales, 255, sizeof x[i].scales);
                x[i].d = x[i].dmin = 0x3c00;
                y[i].d = 1;
            }
        }
        float expected = scalar(x, y, n);
        if (c < 2 && expected != 256*63*14*(c ? 127 : -128)) return false;
        for (Dot f : {base, trial}) {
            float actual = f(x, y, n);
            if (std::memcmp(&actual, &expected, sizeof actual)) return false;
            if (c < 2) edges[c] = actual;
        }
    }
    return true;
}

static bool measure(const char *name, int span, const Q4 *x, const Q8 *y, Dot base, Dot trial) {
    using Clock = std::chrono::steady_clock;
    std::printf(",\"%s\":{\"working_rows\":%d,\"aba_ns\":[", name, span);
    double reference = 0;
    for (int round = -1; round < 7; ++round) {
        if (round >= 0) std::printf("%s[", round ? "," : "");
        int arm = 0;
        for (Dot f : {base, trial, base}) {
            double sum = 0;
            auto start = Clock::now();
            for (int pass = 0; pass < rows/span; ++pass)
                for (int r = 0; r < span; ++r) sum += f(x + r*blocks, y, blocks);
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            if (round == -1 && arm == 0) reference = sum;
            if (sum != reference || ns <= 0) return false;
            if (round >= 0) std::printf("%s%lld", arm ? "," : "", (long long)ns);
            ++arm;
        }
        if (round >= 0) std::printf("]");
    }
    std::printf("],\"checksum\":%.17g}", reference);
    return true;
}

#ifdef REAL_DOT
// Linux: link with -ldl. --gguf FILE ABSOLUTE_BYTE_OFFSET /absolute/path/to/stock.so
// The operator verifies the file digest, tensor name/type/shape and offset with
// the pinned GGUF reader. Only the supplied slice is mapped; no model loading.
using NativeDot = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static NativeDot native_dot;

static float stock(const Q4 *x, const Q8 *y, int n) {
    float out;
    native_dot(n * 256, &out, 0, x, 0, y, 0, 1);
    return out;
}

constexpr size_t matrix_bytes = sizeof(Q4) * blocks * rows;

static bool real_rows(const Q4 *x, size_t offset) {
    Q8 y[blocks];
    for (auto &v : y) fill(v);
    for (int r = 0; r < rows; ++r) {
        const auto *row = x + r*blocks;
        float a = stock(row, y, blocks);
        float b = dot_avx2(row, y, blocks);
        float c = dot_vnni(row, y, blocks);
        if (!std::isfinite(a) || std::memcmp(&a, &b, sizeof a) || std::memcmp(&a, &c, sizeof a)) {
            std::fprintf(stderr, "row=%d", r);
            if (std::isfinite(a)) std::fprintf(stderr, " stock=%a", a);
            if (std::isfinite(b)) std::fprintf(stderr, " avx2=%a", b);
            if (std::isfinite(c)) std::fprintf(stderr, " candidate=%a", c);
            std::fputc('\n', stderr);
            return false;
        }
    }
    std::printf("{\"scope\":\"gguf_ffn_q4_K_seeded_q8_K_single_row_dot\","
                "\"baseline\":\"stock_ggml_vec_dot_q4_K_q8_K\",\"candidate\":\"avx_vnni_split\","
                "\"seed\":173,\"offset\":%zu,\"matrix_bytes\":%zu,\"k\":%d,\"rows_per_arm\":%d,"
                "\"finite_bitwise_stock_avx2_vnni_rows\":%d",
                offset, matrix_bytes, blocks*256, rows, rows);
    if (!measure("warm", warm, x, y, stock, dot_vnni) ||
        !measure("rotating", rows, x, y, stock, dot_vnni)) {
        std::fprintf(stderr, "checksum or clock failure\n");
        return false;
    }
    std::puts("}");
    return true;
}

static int real_probe(const char *file, const char *text, const char *library, bool compare) {
    size_t offset;
    const char *end = text + std::strlen(text);
    auto parsed = std::from_chars(text, end, offset);
    if (parsed.ec != std::errc{} || parsed.ptr != end || offset < 32 || offset % 32) {
        std::fprintf(stderr, "invalid aligned GGUF byte offset\n");
        return 2;
    }
    int fd = open(file, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        std::perror("open GGUF");
        return 1;
    }
    struct stat st;
    char header[8];
    bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
                 st.st_size >= off_t(matrix_bytes) && offset <= size_t(st.st_size) - matrix_bytes &&
                 pread(fd, header, sizeof header, 0) == sizeof header &&
                 !std::memcmp(header, "GGUF\3\0\0\0", sizeof header);
    if (!valid || !compare || library[0] != '/') {
        close(fd);
        std::fprintf(stderr, "%s\n", !valid ? "invalid owned GGUF v3 or matrix range" :
                     !compare ? "AVX-VNNI unavailable" : "absolute stock library path required");
        return 1;
    }
    size_t delta = offset % getpagesize();
    size_t length = matrix_bytes + delta;
    void *mapping = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, offset - delta);
    close(fd);
    if (mapping == MAP_FAILED) {
        std::fprintf(stderr, "cannot map GGUF matrix\n");
        return 1;
    }
    void *handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    auto init = handle ? reinterpret_cast<void (*)()>(dlsym(handle, "ggml_cpu_init")) : nullptr;
    if (init) native_dot = reinterpret_cast<NativeDot>(dlsym(handle, "ggml_vec_dot_q4_K_q8_K"));
    bool success = false;
    if (init && native_dot) {
        // b13559 simd-mappings.h selects the FP16 lookup table even with F16C.
        // ggml_cpu_init populates it; dlopen alone leaves all block scales zero.
        init();
        auto *bytes = static_cast<const uint8_t *>(mapping);
        success = real_rows(reinterpret_cast<const Q4 *>(bytes + delta), offset);
    } else {
        std::fprintf(stderr, "stock library, CPU init or dot symbol unavailable: %s\n", dlerror());
    }
    if (handle) dlclose(handle);
    munmap(mapping, length);
    return success ? 0 : 1;
}
#endif

int main(int argc, char **argv) {
    bool only = argc == 2 && !std::strcmp(argv[1], "--check");
    Dot base = scalar, trial = scalar;
    bool compare = false;
#ifdef X86_DOT
    unsigned a,b,c,d;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __get_cpuid(1, &a,&b,&c,&d) && (c & bit_F16C)) {
        base = trial = dot_avx2;
        if (__get_cpuid_count(7, 0, &a,&b,&c,&d) && a >= 1 &&
            __get_cpuid_count(7, 1, &a,&b,&c,&d) && (a & (1u << 4))) {
            trial = dot_vnni;
            compare = true;
        }
    }
#endif
#ifdef REAL_DOT
    if (argc == 5 && !std::strcmp(argv[1], "--gguf"))
        return real_probe(argv[2], argv[3], argv[4], compare);
#endif
    if (argc != 1 && !only) {
        std::fprintf(stderr, "usage: avx_probe [--check"
#ifdef REAL_DOT
                     " | --gguf FILE OFFSET STOCK_SO"
#endif
                     "]\n");
        return 2;
    }
    float edges[2];
    if (!check(base, trial, edges)) {
        std::fprintf(stderr, "scalar parity failure\n");
        return 1;
    }
    std::printf("{\"scope\":\"synthetic_q4_K_q8_K_dot\",\"baseline\":\"%s\",\"candidate\":%s,"
                "\"checked_cases\":64,\"seed\":173,\"k\":%d,\"rows_per_arm\":%d",
                base == scalar ? "scalar" : "avx2", compare ? "\"avx_vnni_split\"" : "null", blocks*256, rows);
    std::printf(",\"signed_extremes\":[%.9g,%.9g]", edges[0], edges[1]);
    if (!only && compare) {
        std::vector<Q4> x(rows*blocks);
        Q8 y[blocks];
        for (auto &v : x) fill(v);
        for (auto &v : y) fill(v);
        if (!measure("warm", warm, x.data(), y, base, trial) ||
            !measure("rotating", rows, x.data(), y, base, trial)) {
            std::fprintf(stderr, "checksum or clock failure\n");
            return 1;
        }
    }
    std::puts("}");
}
