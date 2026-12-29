#include "deep256_step_dispatch.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <new>
#include <vector>

extern "C" __global__ void deep256_step_stamp(deep256_step::Stamp* stamp) {
    // An executable graph cannot overlap a previous launch of itself. Each
    // marker therefore has exactly one writer and needs no atomic operation.
    const auto sequence = stamp->sequence + 1;
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    stamp->ns = ns;
    stamp->sequence = sequence;
}

namespace deep256_step {
namespace {
struct Markers { cudaGraphNode_t before, after; };

bool add_stamp(cudaGraph_t graph, cudaGraphNode_t& node, Stamp* stamp) {
    cudaKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(&deep256_step_stamp);
    p.gridDim = p.blockDim = dim3(1);
    void* args[] = {&stamp};
    p.kernelParams = args;
    return cudaGraphAddKernelNode(&node, graph, nullptr, 0, &p) == cudaSuccess;
}

bool depend(cudaGraph_t graph, cudaGraphNode_t from, cudaGraphNode_t to) {
    return cudaGraphAddDependencies(graph, &from, &to, 1) == cudaSuccess;
}

template <class Query>
bool neighbors(Query query, cudaGraphNode_t node, std::vector<cudaGraphNode_t>& peers) {
    size_t size = 0;
    if (query(node, nullptr, nullptr, &size) != cudaSuccess) return false;
    peers.resize(size);
    // The v2 query rejects non-default edge data when no metadata buffer is
    // supplied. Do not silently turn a programmatic edge into a full barrier.
    return !size || (query(node, peers.data(), nullptr, &size) == cudaSuccess && size == peers.size());
}
} // namespace

const char* attach(cudaGraph_t clone, const std::array<Target, count>& targets, Probe& probe) {
    constexpr size_t bytes = count * sizeof(Span);
    if (cudaMalloc(reinterpret_cast<void**>(&probe.device), bytes) != cudaSuccess ||
        cudaMemset(probe.device, 0, bytes) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        return "stamp_storage";

    std::array<Markers, count> markers;
    for (unsigned j = 0; j < count; ++j) {
        probe.widths[j] = targets[j].width;
        if (!add_stamp(clone, markers[j].before, &probe.device[j].begin) ||
            !add_stamp(clone, markers[j].after, &probe.device[j].end))
            return "stamp_node";
    }

    const auto lookup = [&](cudaGraphNode_t node) {
        return std::find_if(targets.begin(), targets.end(), [node](const Target& target) {
            return target.node == node;
        });
    };
    std::vector<cudaGraphNode_t> peers;
    try {
        for (unsigned j = 0; j < count; ++j) {
            const auto node = targets[j].node;
            const auto [before, after] = markers[j];
            // Preserve every original edge. Only subdivide its existing order
            // with extra paths: P -> before -> target -> after -> S, or use
            // P's after marker for a directly connected pair of targets.
            // No iteration changes the original neighbor list of a later target.
            if (!neighbors(cudaGraphNodeGetDependencies_v2, node, peers)) return "stamp_predecessors";
            for (auto pred : peers) {
                const auto p = lookup(pred);
                if (!depend(clone, p == targets.end() ? pred : markers[p - targets.begin()].after, before))
                    return "stamp_predecessor_edge";
            }
            if (!neighbors(cudaGraphNodeGetDependentNodes_v2, node, peers)) return "stamp_successors";
            for (auto succ : peers) {
                if (lookup(succ) == targets.end() && !depend(clone, after, succ))
                    return "stamp_successor_edge";
            }
            if (!depend(clone, before, node) || !depend(clone, node, after)) return "stamp_target_edge";
        }
    } catch (const std::bad_alloc&) {
        return "stamp_host_allocation";
    }
    return nullptr;
}
} // namespace deep256_step
