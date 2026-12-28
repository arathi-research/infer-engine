#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace q8band {
namespace detail {
constexpr std::size_t bytes = 64u * 1024u * 1024u;
constexpr std::size_t guard = 4096;
constexpr int warmups = 8, samples = 12, copies = 8;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("q8band: ") + operation + ": " + cudaGetErrorString(status));
}
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&ptr, n), "cudaMalloc"); }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Event {
    cudaEvent_t event = nullptr;
    Event() { check(cudaEventCreate(&event), "cudaEventCreate"); }
    ~Event() { if (event) cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
__device__ inline unsigned char pattern(std::size_t i) {
    unsigned int x = static_cast<unsigned int>(i);
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; x ^= x >> 16;
    return static_cast<unsigned char>(x);
}
__global__ void initialize(unsigned char* a, unsigned char* b) {
    const std::size_t total = bytes + 2 * guard;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += std::size_t(blockDim.x) * gridDim.x) {
        bool edge = i < guard || i >= guard + bytes;
        a[i] = edge ? 0xa5 : pattern(i - guard);
        b[i] = edge ? 0x5a : static_cast<unsigned char>(pattern(i - guard) ^ 0xff);
    }
}
// counts: source data, destination data, source guards, destination guards.
__global__ void validate(const unsigned char* a, const unsigned char* b, unsigned long long* counts) {
    const std::size_t total = bytes + 2 * guard;
    unsigned long long local[4] = {};
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += std::size_t(blockDim.x) * gridDim.x) {
        if (i < guard || i >= guard + bytes) {
            local[2] += a[i] != 0xa5;
            local[3] += b[i] != 0x5a;
        } else {
            unsigned char expected = pattern(i - guard);
            local[0] += a[i] != expected;
            local[1] += b[i] != expected;
        }
    }
    for (int j = 0; j < 4; ++j) if (local[j]) atomicAdd(counts + j, local[j]);
}
} // namespace detail

inline std::string measure(cudaStream_t stream) {
    using namespace detail;
    Buffer src(bytes + 2 * guard), dst(bytes + 2 * guard), counters(4 * sizeof(unsigned long long));
    Event start, stop;
    auto* a = static_cast<unsigned char*>(src.ptr);
    auto* b = static_cast<unsigned char*>(dst.ptr);
    initialize<<<256, 256, 0, stream>>>(a, b);
    check(cudaGetLastError(), "initialize launch");
    for (int i = 0; i < warmups; ++i)
        check(cudaMemcpyAsync(b + guard, a + guard, bytes, cudaMemcpyDeviceToDevice, stream), "warmup copy");
    float elapsed[samples];
    for (int i = 0; i < samples; ++i) {
        check(cudaEventRecord(start.event, stream), "record start");
        for (int j = 0; j < copies; ++j)
            check(cudaMemcpyAsync(b + guard, a + guard, bytes, cudaMemcpyDeviceToDevice, stream), "measured copy");
        check(cudaEventRecord(stop.event, stream), "record stop");
        check(cudaEventSynchronize(stop.event), "synchronize stop");
        check(cudaEventElapsedTime(&elapsed[i], start.event, stop.event), "elapsed time");
        if (!std::isfinite(elapsed[i]) || !(elapsed[i] > 0))
            throw std::runtime_error("q8band: invalid elapsed time");
    }
    check(cudaMemsetAsync(counters.ptr, 0, 4 * sizeof(unsigned long long), stream), "clear counts");
    validate<<<256, 256, 0, stream>>>(a, b, static_cast<unsigned long long*>(counters.ptr));
    check(cudaGetLastError(), "validate launch");
    unsigned long long counts[4];
    check(cudaMemcpyAsync(counts, counters.ptr, sizeof(counts), cudaMemcpyDeviceToHost, stream), "read counts");
    check(cudaStreamSynchronize(stream), "synchronize validation");
    std::ostringstream out;
    out << "{\"version\":1,\"copy_bytes\":" << bytes
        << ",\"guard_bytes_per_side\":" << guard
        << ",\"warmups\":" << warmups << ",\"copies_per_sample\":" << copies
        << ",\"time_unit\":\"ms\",\"pattern\":\"mix32-v1\",\"samples\":[";
    out << std::setprecision(9);
    for (int i = 0; i < samples; ++i) { if (i) out << ','; out << elapsed[i]; }
    out << "],\"validation\":{\"source_bytes\":" << bytes << ",\"destination_bytes\":" << bytes
        << ",\"source_guard_bytes\":" << 2 * guard << ",\"destination_guard_bytes\":" << 2 * guard
        << ",\"source_mismatches\":" << counts[0] << ",\"destination_mismatches\":" << counts[1]
        << ",\"source_guard_mismatches\":" << counts[2] << ",\"destination_guard_mismatches\":" << counts[3] << "}}";
    return out.str();
}
} // namespace q8band
