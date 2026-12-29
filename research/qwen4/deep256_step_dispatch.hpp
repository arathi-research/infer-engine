#pragma once

#include <cuda_runtime_api.h>
#include <array>

namespace deep256_step {
inline constexpr unsigned small = 100, large = 10, count = small + large;

struct Stamp { unsigned long long ns, sequence; };
struct Span { Stamp begin, end; };
struct Target { cudaGraphNode_t node; unsigned width; };
struct Probe {
    Span* device = nullptr;
    std::array<unsigned, count> widths;
    unsigned long long launches = 0;
};

// The caller owns probe.device, including after a partially successful attach.
const char* attach(cudaGraph_t clone, const std::array<Target, count>& targets, Probe& probe);
} // namespace deep256_step
