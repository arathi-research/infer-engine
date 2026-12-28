#include <cuda_runtime_api.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

// The CUDA object supplies the host launch stub, not a device function pointer.
extern "C" void deep256_q8_cta256(const int8_t*, const __half*, const uint8_t*, float*, int);
extern "C" cudaError_t CUDARTAPI __real_cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
extern "C" cudaError_t CUDARTAPI __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __real_cudaGraphExecDestroy(cudaGraphExec_t);

namespace {
constexpr char stock[] = "_ZN6strata7kernels47_GLOBAL__N__ba10d96a_14_native_mmvq_cu_30eb090c6q8sm606kernelILi6ELi32EEEvPKaPK6__halfPKNS1_8Q81BlockEPfii";
constexpr char replacement[] = "deep256_q8_cta256";
constexpr size_t max_nodes = 262144;
// Only changed verifier graphs need tracking. Keep live entries dense: most
// launches are unrelated and must not scan the full capacity on every token.
struct Entry { cudaGraphExec_t exec{}; unsigned n512{}, n8192{}; };
std::array<Entry, 256> entries;
size_t live = 0;
std::mutex mutex;
uint64_t serial = 0;

cudaError_t fail(const char* reason, cudaError_t code = cudaErrorUnknown) {
    std::fprintf(stderr, "deep256 cta256: error %s\n", reason);
    return code;
}
bool aligned(const void* p, uintptr_t alignment) {
    return p && (reinterpret_cast<uintptr_t>(p) % alignment == 0);
}
bool geometry(const cudaKernelNodeParams& p, int n) {
    return p.gridDim.x == std::min(unsigned(n / 8), 492u) && p.gridDim.y == 1 && p.gridDim.z == 1 &&
           p.blockDim.x == 256 && p.blockDim.y == 1 && p.blockDim.z == 1 && p.sharedMemBytes == 13824;
}
struct Args {
    const int8_t* qs;
    const __half* d;
    const uint8_t* x;
    float* y;
    int k, n;
};
bool read_stock(const cudaKernelNodeParams& p, Args& a) {
    if (!p.kernelParams || p.extra) return false;
    for (int i = 0; i < 6; ++i) if (!p.kernelParams[i]) return false;
    a.qs = *static_cast<const int8_t* const*>(p.kernelParams[0]);
    a.d = *static_cast<const __half* const*>(p.kernelParams[1]);
    a.x = *static_cast<const uint8_t* const*>(p.kernelParams[2]);
    a.y = *static_cast<float* const*>(p.kernelParams[3]);
    a.k = *static_cast<const int*>(p.kernelParams[4]);
    a.n = *static_cast<const int*>(p.kernelParams[5]);
    return true;
}
bool valid_args(const Args& a) {
    return aligned(a.qs, 16) && aligned(a.d, alignof(__half)) && aligned(a.x, 4) && aligned(a.y, 4);
}
bool same_args(const cudaKernelNodeParams& p, const Args& a) {
    if (!p.kernelParams || p.extra) return false;
    for (int i = 0; i < 5; ++i) if (!p.kernelParams[i]) return false;
    return *static_cast<const int8_t* const*>(p.kernelParams[0]) == a.qs &&
           *static_cast<const __half* const*>(p.kernelParams[1]) == a.d &&
           *static_cast<const uint8_t* const*>(p.kernelParams[2]) == a.x &&
           *static_cast<float* const*>(p.kernelParams[3]) == a.y &&
           *static_cast<const int*>(p.kernelParams[4]) == a.n;
}
struct Target { cudaGraphNode_t node; Args args; };

cudaError_t instantiate(cudaGraphExec_t* out, cudaGraph_t graph, unsigned long long flags) {
    if (!out || !graph) return fail("invalid_graph", cudaErrorInvalidValue);
    *out = nullptr;
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess || count > max_nodes)
        return fail("node_count");
    std::vector<cudaGraphNode_t> nodes(count);
    size_t got = count;
    if (count && (cudaGraphGetNodes(graph, nodes.data(), &got) != cudaSuccess || got != count))
        return fail("nodes");
    std::vector<Target> targets;
    unsigned n512 = 0, n8192 = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess) return fail("node_type");
        if (type == cudaGraphNodeTypeGraph) return fail("child_graph");
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess) return fail("node_params");
        // Resolve names only in the qualified staging class, not for foreign
        // library kernels whose driver handles need not be runtime symbols.
        if (p.sharedMemBytes != 13824) continue;
        const char* name = nullptr;
        if (cudaFuncGetName(&name, p.func) != cudaSuccess || !name) return fail("node_symbol");
        if (std::strcmp(name, replacement) == 0) return fail("already_replaced");
        if (std::strcmp(name, stock) != 0) continue;
        Args a{};
        if (!read_stock(p, a)) return fail("stock_args");
        if (a.k != 2048 || (a.n != 512 && a.n != 8192)) continue;
        if (!valid_args(a) || !geometry(p, a.n)) return fail("stock_geometry");
        targets.push_back({node, a});
        if (a.n == 512) ++n512; else ++n8192;
    }
    if (targets.empty()) {
        cudaError_t e = __real_cudaGraphInstantiate(out, graph, flags);
        return e == cudaSuccess ? e : fail("instantiate", e);
    }
    if (live == entries.size()) return fail("exec_capacity");
    const void* candidate = reinterpret_cast<const void*>(&deep256_q8_cta256);
    const char* name = nullptr;
    if (cudaFuncGetName(&name, candidate) != cudaSuccess || !name || std::strcmp(name, replacement))
        return fail("replacement_symbol");
    if (cudaFuncSetAttribute(candidate, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
        return fail("carveout");
    cudaGraph_t clone = nullptr;
    if (cudaGraphClone(&clone, graph) != cudaSuccess) return fail("clone");
    const char* reason = nullptr;
    for (const Target& target : targets) {
        cudaGraphNode_t node = nullptr;
        cudaKernelNodeParams p{};
        if (cudaGraphNodeFindInClone(&node, target.node, clone) != cudaSuccess ||
            cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess) { reason = "clone_node"; break; }
        Args a = target.args;
        void* args[] = {&a.qs, &a.d, &a.x, &a.y, &a.n};
        p.func = const_cast<void*>(candidate);
        p.kernelParams = args;
        p.extra = nullptr;
        if (cudaGraphKernelNodeSetParams(node, &p) != cudaSuccess) { reason = "set_params"; break; }
        cudaKernelNodeParams check{};
        const char* actual = nullptr;
        if (cudaGraphKernelNodeGetParams(node, &check) != cudaSuccess ||
            cudaFuncGetName(&actual, check.func) != cudaSuccess || !actual ||
            std::strcmp(actual, replacement) || !geometry(check, a.n) || !same_args(check, a)) {
            reason = "readback"; break;
        }
    }
    cudaError_t result = cudaSuccess;
    cudaGraphExec_t exec = nullptr;
    if (!reason) result = __real_cudaGraphInstantiate(&exec, clone, flags);
    cudaError_t destroyed = cudaGraphDestroy(clone);
    if (reason || destroyed != cudaSuccess) {
        if (exec) (void)__real_cudaGraphExecDestroy(exec);
        return fail(reason ? reason : "clone_destroy");
    }
    if (result != cudaSuccess) return fail("instantiate", result);
    if (!exec) return fail("null_exec");
    entries[live++] = {exec, n512, n8192};
    *out = exec;
    return cudaSuccess;
}
} // namespace

extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphInstantiate(cudaGraphExec_t* out, cudaGraph_t graph, unsigned long long flags) {
    std::lock_guard<std::mutex> lock(mutex);
    try { return instantiate(out, graph, flags); }
    catch (const std::bad_alloc&) { return fail("host_allocation", cudaErrorMemoryAllocation); }
}
extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex);
    cudaError_t result = __real_cudaGraphLaunch(exec, stream);
    if (result != cudaSuccess) return fail("launch", result);
    for (size_t i = 0; i < live; ++i) if (entries[i].exec == exec) {
        const auto& e = entries[i];
        ++serial;
        if ((serial - 1) % 32 == 0)
            std::fprintf(stderr, "deep256 cta256: launch %llu %u %u\n",
                         static_cast<unsigned long long>(serial), e.n512, e.n8192);
        break;
    }
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphExecDestroy(cudaGraphExec_t exec) {
    std::lock_guard<std::mutex> lock(mutex);
    cudaError_t result = __real_cudaGraphExecDestroy(exec);
    if (result != cudaSuccess) return fail("exec_destroy", result);
    for (size_t i = 0; i < live; ++i) if (entries[i].exec == exec) {
        entries[i] = entries[--live];
        break;
    }
    return cudaSuccess;
}
