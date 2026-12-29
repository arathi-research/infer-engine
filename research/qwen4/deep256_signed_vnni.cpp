// Isolated IQ4_XS signed group arithmetic, not the complete native kernel.
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr int8_t table[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

static void oracle(const int8_t *w, const int8_t *a, int scale, int32_t *out) {
    for (int lane = 0; lane < 8; ++lane) {
        int sum = 0;
        for (int j = 0; j < 4; ++j)
            sum += int(w[4 * lane + j]) * int(a[4 * lane + j]);
        out[lane] = sum * scale;
    }
}

// This reproduces the source's sign-folding group, including byte -128.
__attribute__((target("avx2"), noinline))
static void stock_group(const int8_t *w, const int8_t *a, int scale, int32_t *out) {
    const __m256i x = _mm256_loadu_si256((const __m256i *)w);
    const __m256i y = _mm256_loadu_si256((const __m256i *)a);
    const __m256i pairs = _mm256_maddubs_epi16(
        _mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
    const __m256i lanes = _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale));
    _mm256_storeu_si256((__m256i *)out, lanes);
}

extern "C" __attribute__((target("avx2,avxvnni"), noinline))
void signed_vnni_group(const int8_t *w, const int8_t *a, int scale, int32_t *out) {
    alignas(32) int32_t pairs[16];
    for (int h = 0; h < 2; ++h) {
        const __m128i x = _mm_loadu_si128((const __m128i *)(w + 16 * h));
        const __m128i y = _mm_loadu_si128((const __m128i *)(a + 16 * h));
        const __m256i p = _mm256_dpwssd_avx_epi32(
            _mm256_setzero_si256(), _mm256_cvtepi8_epi16(x), _mm256_cvtepi8_epi16(y));
        _mm256_store_si256((__m256i *)(pairs + 8 * h), p);
    }
    for (int lane = 0; lane < 8; ++lane)
        out[lane] = (pairs[2 * lane] + pairs[2 * lane + 1]) * scale;
}

struct GuardPage {
    size_t size;
    uint8_t *mapping;
    uint8_t *page;
    GuardPage() : size(size_t(sysconf(_SC_PAGESIZE))), mapping(nullptr), page(nullptr) {
        if (size < 64) std::exit(2);
        mapping = static_cast<uint8_t *>(mmap(nullptr, 3 * size, PROT_NONE,
                                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (mapping == MAP_FAILED) std::exit(2);
        page = mapping + size;
        writable();
    }
    void writable() {
        if (mprotect(page, size, PROT_READ | PROT_WRITE)) std::exit(2);
    }
    void readonly() {
        if (mprotect(page, size, PROT_READ)) std::exit(2);
    }
    ~GuardPage() { munmap(mapping, 3 * size); }
};

struct Output {
    int32_t before[8];
    int32_t lanes[8];
    int32_t after[8];
    Output() { std::memset(this, 0x5a, sizeof(*this)); }
    bool intact() const {
        for (int i = 0; i < 8; ++i)
            if (before[i] != 0x5a5a5a5a || after[i] != 0x5a5a5a5a) return false;
        return true;
    }
};

static uint32_t rng = 173;
static uint32_t next() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

// Native tree8 order, applied to the single block's integer lanes converted to float.
static float reduce(const int32_t *v) {
    float x[8];
    for (int i = 0; i < 8; ++i) x[i] = float(v[i]);
    return ((x[0] + x[4]) + (x[2] + x[6])) +
           ((x[1] + x[5]) + (x[3] + x[7]));
}

static void print_count(const char *name, bool available, int value) {
    if (available) std::printf(",\"%s\":%d", name, value);
    else std::printf(",\"%s\":null", name);
}

int main(int argc, char **argv) {
    const bool scalar = argc == 2 && std::strcmp(argv[1], "scalar") == 0;
    if (argc > 2 || (argc == 2 && !scalar)) return 2;
    __builtin_cpu_init();
    const bool avx2 = !scalar && __builtin_cpu_supports("avx2");
    const bool vnni = avx2 && __builtin_cpu_supports("avxvnni");
    GuardPage weights, activations;
    int legal_groups = 0, extreme_groups = 0, stock_legal = 0, stock_extreme = 0;
    int candidate_legal = 0, candidate_extreme = 0, unexplained = 0;
    int stock_reductions = 0, candidate_reductions = 0, guards = 0;

    for (int c = 0; c < 1024; ++c) {
        int32_t reference[8] = {}, stock_sum[8] = {}, candidate_sum[8] = {};
        const bool extreme = c >= 768;
        const int groups = c < 16 ? c % 8 + 1 : 8;
        for (int g = 0; g < groups; ++g) {
            weights.writable();
            activations.writable();
            // Offset zero ends exactly at the inaccessible page; other offsets
            // test actual unaligned loads, with a checked red zone after them.
            const int offset = (c + g) % 16;
            int8_t *w = reinterpret_cast<int8_t *>(weights.page + weights.size - 32 - offset);
            int8_t *a = reinterpret_cast<int8_t *>(activations.page + activations.size - 32 - offset);
            std::memset(weights.page, 0x5a, weights.size);
            std::memset(activations.page, 0x5a, activations.size);
            const int scale = (g * 13 + c * 7) % 64 - 32;
            for (int i = 0; i < 32; ++i) {
                int code = c < 32 ? (c + i + g) % 16 : next() % 16;
                w[i] = table[code];
                int value = c < 32 ? ((i & 1) ? 127 : -127) : int(next() % 255) - 127;
                if (extreme && (i == 0 || c == 768)) {
                    value = -128;
                    w[i] = table[(c + g + i) % 8];
                }
                a[i] = int8_t(value);
            }
            weights.readonly();
            activations.readonly();
            Output ref, stock, candidate;
            oracle(w, a, scale, ref.lanes);
            if (avx2) stock_group(w, a, scale, stock.lanes);
            if (vnni) signed_vnni_group(w, a, scale, candidate.lanes);
            bool fold_bad = false;
            for (int lane = 0; lane < 8; ++lane) {
                int folded = 0;
                for (int j = 0; j < 4; ++j) {
                    const int x = w[4 * lane + j], y = a[4 * lane + j];
                    const int signed_y = x < 0 ? (y == -128 ? -128 : -y) : y;
                    folded += (x < 0 ? -x : x) * signed_y;
                }
                if (avx2 && stock.lanes[lane] != folded * scale) fold_bad = true;
                reference[lane] += ref.lanes[lane];
                if (avx2) stock_sum[lane] += stock.lanes[lane];
                if (vnni) candidate_sum[lane] += candidate.lanes[lane];
            }
            const bool stock_bad = avx2 && std::memcmp(ref.lanes, stock.lanes, sizeof(ref.lanes));
            const bool candidate_bad = vnni && std::memcmp(ref.lanes, candidate.lanes, sizeof(ref.lanes));
            if (extreme) {
                ++extreme_groups;
                stock_extreme += stock_bad;
                candidate_extreme += candidate_bad;
            } else {
                ++legal_groups;
                stock_legal += stock_bad;
                candidate_legal += candidate_bad;
            }
            unexplained += fold_bad;
            guards += !ref.intact() || (avx2 && !stock.intact()) || (vnni && !candidate.intact());
            for (int i = 0; i < offset; ++i)
                guards += uint8_t(w[32 + i]) != 0x5a || uint8_t(a[32 + i]) != 0x5a;
        }
        if (avx2) stock_reductions += reduce(reference) != reduce(stock_sum);
        if (vnni) candidate_reductions += reduce(reference) != reduce(candidate_sum);
    }
    // Pair <= 2*127*128=32512; group-accumulated lane <= 4*127*128*32*8=16646144.
    std::printf("{\"seed\":173,\"legal_blocks\":768,\"extreme_blocks\":256");
    std::printf(",\"legal_groups\":%d,\"extreme_groups\":%d", legal_groups, extreme_groups);
    std::printf(",\"avx2\":%s,\"vnni\":%s", avx2 ? "true" : "false", vnni ? "true" : "false");
    print_count("stock_legal_mismatches", avx2, stock_legal);
    print_count("stock_extreme_mismatches", avx2, stock_extreme);
    print_count("candidate_legal_mismatches", vnni, candidate_legal);
    print_count("candidate_extreme_mismatches", vnni, candidate_extreme);
    print_count("unexplained_stock_mismatches", avx2, unexplained);
    print_count("stock_reduction_mismatches", avx2, stock_reductions);
    print_count("candidate_reduction_mismatches", vnni, candidate_reductions);
    std::printf(",\"guard_failures\":%d,\"pair_bound\":32512", guards);
    std::printf(",\"lane_bound\":16646144}\n");
}
