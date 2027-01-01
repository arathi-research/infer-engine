// llama.cpp b13559, ggml-cuda/vecdotq.cuh: vec_dot_q4_K_q8_1_impl_vmmq.
// One VDR=2 lane per thread, both QR=2 planes. Quant payloads only: no
// scale/min unpack, float epilogue, row reduction, MMQ or serving claim.
// CPU-only build: c++ -std=c++17 -O2 -x c++ ptx_probe.cu -o oracle
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

constexpr int blocks = 16384, lanes = blocks * 16;
struct alignas(16) Partial {
    int dot[2], sum[2];
};
static_assert(sizeof(Partial) == 16 && sizeof(int) == 4);

[[noreturn]] static void fail(const char* reason) {
    std::fprintf(stderr, "%s\n", reason);
    std::exit(1);
}

// Iterate in logical K order independently of the two-word device loads.
// Four lanes partition each pair of 32-value activation blocks.
static void oracle(const unsigned char* w, const unsigned char* x, Partial* result) {
    for (int k = 0; k < 256; ++k) {
        const int half = (k / 32) % 2;
        const int q = (w[32 * (k / 64) + k % 32] >> (4 * half)) & 15;
        Partial& p = result[4 * (k / 64) + (k % 16) / 4];
        const int u = x[k] < 128 ? x[k] : x[k] - 256;
        p.dot[half] += q * u;
        p.sum[half] += u;
    }
}

struct Fixture {
    std::vector<int> w = std::vector<int>(blocks * 32);
    std::vector<int> x = std::vector<int>(blocks * 64);
    std::vector<Partial> expected = std::vector<Partial>(lanes);

    Fixture() {
        std::mt19937 rng(173);
        for (int b = 0; b < blocks; ++b) {
            auto* q = reinterpret_cast<unsigned char*>(w.data() + 32 * b);
            auto* u = reinterpret_cast<unsigned char*>(x.data() + 64 * b);
            for (int i = 0; i < 128; ++i) q[i] = b < 2 ? 255 : b == 2 ? 0xf0 : rng();
            for (int i = 0; i < 256; ++i) {
                u[i] = b == 0 ? 128 : b == 1 ? 127 : b == 2 ? (i % 2 ? 127 : 129) : rng();
            }
            oracle(q, u, expected.data() + 16 * b);
        }
        for (int i = 0; i < 48; ++i) {
            const int sum = i < 16 ? -1024 : i < 32 ? 1016 : 0;
            for (int h = 0; h < 2; ++h) {
                if (expected[i].sum[h] != sum || expected[i].dot[h] != 15 * sum) fail("oracle bounds");
            }
        }
    }
};

#ifdef __CUDACC__
// Replace only the two dependent weighted dots per plane. Keep the two
// sum chains intact; the split costs one additional integer add per plane.
// |dot| <= 8 * 15 * 128, so reordering is exact even for -128.
__device__ __forceinline__ int independent(int q, int u) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(result) : "r"(q), "r"(u));
    return result;
}

template<bool split>
__device__ __forceinline__ void lane(const int* w, const int* x, Partial* out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = tid % 4;
    w += (tid / 4) * 8 + offset;
    x += (tid / 4) * 16 + offset;
    Partial p;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int a = (w[0] >> (4 * h)) & 0x0f0f0f0f;
        const int b = (w[4] >> (4 * h)) & 0x0f0f0f0f;
        const int u = x[8 * h], v = x[8 * h + 4];
        if constexpr (split) p.dot[h] = independent(a, u) + independent(b, v);
        else p.dot[h] = __dp4a(b, v, __dp4a(a, u, 0));
        p.sum[h] = __dp4a(0x01010101, v, __dp4a(0x01010101, u, 0));
    }
    out[tid] = p;
}

extern "C" __global__ void q4k_intrinsic(const int* w, const int* x, Partial* out) {
    lane<false>(w, x, out);
}
extern "C" __global__ void q4k_split(const int* w, const int* x, Partial* out) {
    lane<true>(w, x, out);
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

// Byte grants on pipes, as in the research device guard. The owner must
// hold the exclusive lane and enforce a wall deadline through process exit.
static void grant(char phase) {
    if (std::putchar(phase) == EOF || std::fflush(stdout) || std::getchar() != phase) fail("grant denied");
}

static void measure(const Fixture& f) {
    grant('R');
    int count;
    check(cudaGetDeviceCount(&count));
    if (count != 1) fail("require one visible device");
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 6) fail("require SM86");
    grant('G');

    int *w, *x;
    Partial* out;
    const size_t bytes = lanes * sizeof(Partial);
    check(cudaMalloc(&w, f.w.size() * sizeof(int)));
    check(cudaMalloc(&x, f.x.size() * sizeof(int)));
    check(cudaMalloc(&out, bytes));
    check(cudaMemcpy(w, f.w.data(), f.w.size() * sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMemcpy(x, f.x.data(), f.x.size() * sizeof(int), cudaMemcpyHostToDevice));
    auto launch = [&](bool split) {
        constexpr int threads = 256;
        static_assert(lanes % threads == 0);
        if (split) q4k_split<<<lanes / threads, threads>>>(w, x, out);
        else q4k_intrinsic<<<lanes / threads, threads>>>(w, x, out);
    };
    std::vector<Partial> actual(lanes);
    for (bool split : {false, true}) {
        check(cudaMemset(out, split ? 0xa5 : 0x5a, bytes));
        launch(split);
        check(cudaGetLastError());
        check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(actual.data(), f.expected.data(), bytes)) fail(split ? "PTX parity" : "intrinsic parity");
    }
    constexpr int warmups = 32, repeats = 128, triplets = 12;
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int i = 0; i < warmups; ++i) {
        launch(false);
        launch(true);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    float ms[triplets][3];
    for (auto& row : ms) {
        for (int arm = 0; arm < 3; ++arm) {
            check(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) launch(arm == 1);
            check(cudaEventRecord(stop));
            check(cudaGetLastError());
            check(cudaEventSynchronize(stop));
            check(cudaEventElapsedTime(&row[arm], start, stop));
            if (!(row[arm] > 0 && std::isfinite(row[arm]))) fail("invalid event time");
        }
    }
    std::printf("{\"scope\":\"q4k_mmvq_integer_lane\",\"sm\":86,\"lanes\":%d,\"parity\":true,"
                "\"warmups_per_arm\":%d,\"launches_per_sample\":%d,\"intrinsic_split_intrinsic_ms\":[",
                lanes, warmups, repeats);
    for (int i = 0; i < triplets; ++i) {
        std::printf("%s[%.9g,%.9g,%.9g]", i ? "," : "", ms[i][0], ms[i][1], ms[i][2]);
    }
    std::puts("]}");
    grant('D');
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaFree(out));
    check(cudaFree(x));
    check(cudaFree(w));
}
#endif

int main(int argc, char** argv) {
#ifdef __CUDACC__
    if (argc == 2 && !std::strcmp(argv[1], "--execute")) {
        measure(Fixture{});
        return 0;
    }
#else
    (void)argv;
#endif
    if (argc != 1) fail("invalid probe arguments");
    const Fixture f;
    long long dots[2] = {}, sums[2] = {};
    for (const Partial& p : f.expected) {
        for (int h = 0; h < 2; ++h) {
            dots[h] += p.dot[h];
            sums[h] += p.sum[h];
        }
    }
    std::printf("{\"mode\":\"cpu_oracle\",\"lanes\":%d,\"dots\":[%lld,%lld],\"sums\":[%lld,%lld]}\n",
                lanes, dots[0], dots[1], sums[0], sums[1]);
}
