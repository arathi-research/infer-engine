// Synthetic SM86 ceilings. All allocation, initialization and checking are outside the timed regions.
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr size_t bytes = 256ULL << 20;
constexpr int n = 4096;
constexpr size_t elements = size_t(n) * n;
static_assert(bytes >= 2 * elements * sizeof(uint16_t) && bytes >= elements * sizeof(float));
using Samples = std::array<double, 7>;

[[noreturn]] void fail(const char* what, const char* error) {
    std::fprintf(stderr, "%s: %s\n", what, error);
    std::exit(1);
}
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) fail(what, cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) fail(what, cublasGetStatusString(status));
}
#define CHECK(x) check((x), #x)

struct Timer {
    cudaStream_t stream;
    cudaEvent_t start, stop;

    template<class Operation> Samples measure(Operation op) const {
        for (int i = 0; i < 3; ++i) op();
        CHECK(cudaStreamSynchronize(stream));
        Samples ms;
        for (double& sample : ms) {
            CHECK(cudaEventRecord(start, stream));
            op();
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float elapsed;
            CHECK(cudaEventElapsedTime(&elapsed, start, stop));
            sample = elapsed;
        }
        return ms;
    }
};

void report(const char* key, const char* unit, double work, Samples ms) {
    std::printf(",\"%s\":{\"unit\":\"%s\",\"ms\":[", key, unit);
    for (size_t i = 0; i < ms.size(); ++i) {
        if (!(ms[i] > 0) || !std::isfinite(ms[i])) fail(key, "invalid sample");
        std::printf("%s%.9g", i ? "," : "", ms[i]);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("],\"median\":%.9g,\"peak\":%.9g}", 1000 * work / ms[3], 1000 * work / ms[0]);
}
}  // namespace

int main() {
    CHECK(cudaSetDevice(0));
    cudaDeviceProp gpu{};
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major != 8 || gpu.minor != 6) fail("device", "expected SM86");
    int driver, runtime, core, mem;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    CHECK(cudaDeviceGetAttribute(&core, cudaDevAttrClockRate, 0));
    CHECK(cudaDeviceGetAttribute(&mem, cudaDevAttrMemoryClockRate, 0));
    Timer timer{};
    CHECK(cudaStreamCreateWithFlags(&timer.stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&timer.start));
    CHECK(cudaEventCreate(&timer.stop));
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle, timer.stream));
    int blas;
    CHECK(cublasGetVersion(handle, &blas));
    uint16_t *src, *a;
    float *dst, *c;
    CHECK(cudaMallocHost(&src, bytes));
    CHECK(cudaMallocHost(&dst, bytes));
    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&c, bytes));

    std::printf("{\"device\":\"%s\",\"driver_api\":%d,\"runtime\":%d,\"cublas\":%d,"
                "\"nominal_core_khz\":%d,\"nominal_mem_khz\":%d,\"bytes\":%zu,\"gemm_n\":%d",
                gpu.name, driver, runtime, blas, core, mem, bytes, n);
    uint32_t state = 173;
    for (size_t i = 0; i < bytes / sizeof(*src); ++i) {
        state = state * 1664525u + 1013904223u;
        src[i] = uint16_t(state >> 16);
    }
    auto verify = [&](const char* name) {
        if (std::memcmp(src, dst, bytes)) fail(name, "copy mismatch");
    };
    auto copy = [&](void* to, const void* from, cudaMemcpyKind kind) {
        CHECK(cudaMemcpyAsync(to, from, bytes, kind, timer.stream));
    };
    constexpr double gb = bytes / 1e9;
    auto h2d = timer.measure([&] { copy(a, src, cudaMemcpyHostToDevice); });
    copy(dst, a, cudaMemcpyDeviceToHost);
    CHECK(cudaStreamSynchronize(timer.stream));
    verify("h2d");
    report("h2d", "GB/s", gb, h2d);
    std::memset(dst, 0, bytes);
    auto d2d = timer.measure([&] { copy(c, a, cudaMemcpyDeviceToDevice); });
    copy(dst, c, cudaMemcpyDeviceToHost);
    CHECK(cudaStreamSynchronize(timer.stream));
    verify("d2d");
    report("d2d_read_write", "GB/s", 2 * gb, d2d);
    std::memset(dst, 0, bytes);
    auto d2h = timer.measure([&] { copy(dst, c, cudaMemcpyDeviceToHost); });
    verify("d2h");
    report("d2h", "GB/s", gb, d2h);

    for (cudaDataType_t dtype : {CUDA_R_16F, CUDA_R_16BF}) {
        const bool bf = dtype == CUDA_R_16BF;
        const char* name = bf ? "bf16" : "fp16";
        const uint16_t one = bf ? 0x3f80 : 0x3c00;
        // Column-major outer product of row and column signs, summed n times exactly in FP32.
        for (size_t i = 0; i < elements; ++i) {
            src[i] = one | ((i % n) % 2 ? 0x8000 : 0);
            src[elements + i] = one | ((i / n) % 3 == 1 ? 0x8000 : 0);
        }
        CHECK(cudaMemcpyAsync(a, src, 2 * elements * sizeof(*src), cudaMemcpyHostToDevice, timer.stream));
        CHECK(cudaMemsetAsync(c, 0xff, elements * sizeof(*c), timer.stream));
        const float alpha = 1, beta = 0;
        const auto ms = timer.measure([&] {
            CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, a, dtype, n,
                               a + elements, dtype, n, &beta, c, CUDA_R_32F, n,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        });
        CHECK(cudaMemcpyAsync(dst, c, elements * sizeof(*c), cudaMemcpyDeviceToHost, timer.stream));
        CHECK(cudaStreamSynchronize(timer.stream));
        for (size_t i = 0; i < elements; ++i) {
            const bool negative = bool((i % n) % 2) != ((i / n) % 3 == 1);
            if (dst[i] != (negative ? -n : n)) fail(name, "GEMM mismatch");
        }
        report(name, "TFLOP/s", 2.0 * n * n * n / 1e12, ms);
    }
    auto host_copy = [&] {
        std::memcpy(dst, src, bytes);
        // The intermediate copies are observations too, even though only the last is compared.
        asm volatile("" : : "r"(dst) : "memory");
    };
    host_copy();
    Samples host;
    using Clock = std::chrono::steady_clock;
    for (double& sample : host) {
        const auto start = Clock::now();
        host_copy();
        sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    verify("host");
    report("host_copy", "GB/s", gb, host);
    report("host_read_write", "GB/s", 2 * gb, host);
    CHECK(cublasDestroy(handle));
    CHECK(cudaFree(a));
    CHECK(cudaFree(c));
    CHECK(cudaFreeHost(src));
    CHECK(cudaFreeHost(dst));
    CHECK(cudaEventDestroy(timer.start));
    CHECK(cudaEventDestroy(timer.stop));
    CHECK(cudaStreamDestroy(timer.stream));
    std::puts("}");
}
