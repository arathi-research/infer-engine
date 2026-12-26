// Isolated IQ4_XS code-byte unpack, not a dot product or serving benchmark.
#include "deep256_iq4_ptx.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr unsigned selectors = 65536, mixed = 1000000, seed = 57;
constexpr unsigned block = 256, threads = 262144;
constexpr unsigned groups = ((selectors + mixed + 4 * block - 1) / (4 * block)) * block;
constexpr unsigned warmup = 32, launches = 128, brackets = 12;
static_assert(threads <= groups && threads % block == 0);

void checked(cudaError_t result, const char* call) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(result));
        std::exit(1);
    }
}
#define CUDA(call) checked((call), #call)

// Four independent packed words per thread. Check the two uint4 stores in
// their actual order, including the zero-padded tail of the last block.
void reference(uint32_t q, unsigned& lo, unsigned& hi) {
    lo = hi = 0;
    for (unsigned shift = 0; shift < 32; shift += 8, q >>= 8) {
        lo |= uint32_t(uint8_t(book[q & 15])) << shift;
        hi |= uint32_t(uint8_t(book[(q >> 4) & 15])) << shift;
    }
}

bool validate(uint4* in, uint4* out) {
    std::vector<uint4> input(groups), expected(2 * groups), actual(2 * groups);
    std::mt19937 rng(seed);
    auto word = [&](unsigned i) -> uint32_t {
        if (i < selectors) return i | ((i ^ 0xffffu) << 16);
        return i < selectors + mixed ? rng() : 0;
    };
    for (unsigned i = 0; i < groups; ++i) {
        const uint4 q = {word(4*i), word(4*i+1), word(4*i+2), word(4*i+3)};
        input[i] = q;
        uint4 &lo = expected[2*i], &hi = expected[2*i+1];
        reference(q.x, lo.x, hi.x);
        reference(q.y, lo.y, hi.y);
        reference(q.z, lo.z, hi.z);
        reference(q.w, lo.w, hi.w);
    }
    CUDA(cudaMemcpy(in, input.data(), groups * sizeof(uint4), cudaMemcpyHostToDevice));
    const size_t bytes = actual.size() * sizeof(uint4);
    for (bool delta : {false, true}) {
        CUDA(cudaMemset(out, 0, bytes)); // don't let stock mask a missed store
        if (delta) candidate<<<groups / block, block>>>(in, out);
        else stock<<<groups / block, block>>>(in, out);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), bytes)) {
            std::fprintf(stderr, "%s disagrees with scalar IQ4_XS\n", delta ? "candidate" : "stock");
            return false;
        }
    }
    return true;
}

void batch(bool delta, unsigned count, const uint4* in, uint4* out) {
    for (unsigned i = 0; i < count; ++i) {
        if (delta) candidate<<<threads / block, block>>>(in, out);
        else stock<<<threads / block, block>>>(in, out);
    }
    CUDA(cudaGetLastError());
}
} // namespace

int main(int argc, char**) {
    if (argc != 1) return 2;
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 6) {
        std::fprintf(stderr, "Expected SM86, got %d.%d\n", prop.major, prop.minor);
        return 1;
    }
    uint4 *in, *out;
    CUDA(cudaMalloc(&in, groups * sizeof(uint4)));
    CUDA(cudaMalloc(&out, 2 * groups * sizeof(uint4)));
    if (!validate(in, out)) return 1;

    cudaEvent_t events[4];
    for (auto& event : events) CUDA(cudaEventCreate(&event));
    batch(false, warmup, in, out);
    batch(true, warmup, in, out);
    float ms[3][brackets];
    for (unsigned i = 0; i < brackets; ++i) {
        CUDA(cudaEventRecord(events[0]));
        for (unsigned arm = 0; arm < 3; ++arm) {
            batch(arm == 1, launches, in, out);
            CUDA(cudaEventRecord(events[arm+1]));
        }
        CUDA(cudaEventSynchronize(events[3]));
        for (unsigned arm = 0; arm < 3; ++arm) {
            float& t = ms[arm][i];
            CUDA(cudaEventElapsedTime(&t, events[arm], events[arm+1]));
            if (!(t > 0) || !std::isfinite(t)) {
                std::fprintf(stderr, "Invalid CUDA event duration\n");
                return 1;
            }
        }
    }
    for (auto event : events) CUDA(cudaEventDestroy(event));
    CUDA(cudaFree(out));
    CUDA(cudaFree(in));

    std::printf("{\"sm\":86,\"selectors_per_half\":%u,\"mixed_words\":%u,\"mt19937_seed\":%u,"
                "\"stock_and_candidate_exact_vs_scalar\":true,\"threads_per_launch\":%u,"
                "\"words_per_thread\":4,\"warmup_launches_per_kernel\":%u,"
                "\"launches_per_sample\":%u,\"brackets\":%u",
                selectors, mixed, seed, threads, warmup, launches, brackets);
    const char* names[] = {"a1_ms", "b_ms", "a2_ms"};
    for (unsigned arm = 0; arm < 3; ++arm) {
        std::printf(",\"%s\":[", names[arm]);
        for (unsigned i = 0; i < brackets; ++i) std::printf("%s%.9g", i ? "," : "", ms[arm][i]);
        std::putchar(']');
    }
    std::puts("}");
}
