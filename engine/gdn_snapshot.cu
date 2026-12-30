#include "gdn_snapshot.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace infer {
namespace {

constexpr unsigned lanes = 32;
constexpr unsigned warps_per_block = 8;
constexpr std::size_t row_bytes = lanes * sizeof(uint4);
constexpr std::size_t vram_floor = std::size_t{1536} << 20;
constexpr std::size_t vram_margin = std::size_t{4} << 20;

struct Geometry {
    unsigned rows;
    unsigned stripes;

    constexpr std::size_t payload() const noexcept { return rows * row_bytes; }
    constexpr std::size_t tag_bytes() const noexcept { return stripes * sizeof(std::uint64_t); }
    constexpr std::size_t storage() const noexcept { return payload() + tag_bytes() + sizeof(unsigned); }
};

constexpr Geometry production{GdnSnapshot::payload_bytes / row_bytes, 16384};
static_assert(sizeof(uint4) == 16 && sizeof(unsigned) == 4);
static_assert(production.payload() == GdnSnapshot::payload_bytes && production.rows >= production.stripes);
static_assert(production.storage() == GdnSnapshot::storage_bytes && production.storage() <= (64u << 20));

struct Region {
    void* data;
    Geometry shape;

    std::uint64_t* tags() const noexcept {
        return reinterpret_cast<std::uint64_t*>(static_cast<unsigned char*>(data) + shape.payload());
    }
    unsigned* status() const noexcept {
        return reinterpret_cast<unsigned*>(static_cast<unsigned char*>(data) + shape.payload() + shape.tag_bytes());
    }
};

[[noreturn]] void fail(const char* operation, const char* message) {
    throw std::runtime_error(std::string("GDN snapshot: ") + operation + ": " + message);
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void report_cleanup(cudaError_t status, const char* operation) noexcept {
    if (status != cudaSuccess)
        std::fprintf(stderr, "GDN snapshot: %s: %s\n", operation, cudaGetErrorString(status));
}

void free_on_device(void* ptr, int device) noexcept {
    if (!ptr) return;
    int previous = -1;
    const auto current = cudaGetDevice(&previous);
    report_cleanup(current, "query CUDA device for cleanup");
    bool switched = false;
    if (current == cudaSuccess && previous != device) {
        const auto status = cudaSetDevice(device);
        report_cleanup(status, "select owning CUDA device for cleanup");
        switched = status == cudaSuccess;
    }
    report_cleanup(cudaFree(ptr), "release device allocation");
    if (switched) report_cleanup(cudaSetDevice(previous), "restore active CUDA device after cleanup");
}

class Allocation final {
public:
    Allocation(int device, std::size_t bytes) : device_(device) {
        check(cudaMalloc(&ptr_, bytes), "allocate device storage");
    }
    ~Allocation() noexcept { free_on_device(ptr_, device_); }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    void* get() const noexcept { return ptr_; }
    void* release() noexcept {
        void* ptr = ptr_;
        ptr_ = nullptr;
        return ptr;
    }

private:
    void* ptr_ = nullptr;
    int device_;
};

// A checked synchronous status read drains the stream on success. If an
// enqueue or read fails, drain before releasing or reusing its buffers.
class Pending final {
public:
    Pending() = default;
    ~Pending() noexcept {
        if (active_) report_cleanup(cudaStreamSynchronize(nullptr), "fence failed device operation");
    }
    Pending(const Pending&) = delete;
    Pending& operator=(const Pending&) = delete;
    void drained() noexcept { active_ = false; }

private:
    bool active_ = true;
};

int active_device() {
    int device = -1;
    check(cudaGetDevice(&device), "query active CUDA device");
    return device;
}

int sm86_device() {
    const int device = active_device();
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "query CUDA device properties");
    if (properties.major != 8 || properties.minor != 6) fail("select device", "requires CUDA SM86");
    return device;
}

void require_owner(int device) {
    if (active_device() != device) fail("select device", "wrong active CUDA device");
}

void require_headroom(std::size_t new_bytes) {
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "query VRAM headroom");
    if (free < vram_floor + vram_margin + new_bytes)
        fail("allocate device storage", "insufficient VRAM headroom");
}

void require_live(const void* live, int device) {
    const auto address = reinterpret_cast<std::uintptr_t>(live);
    if (!live || address % alignof(uint4)) fail("check live GDN", "null or unaligned device pointer");
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, live), "query live GDN memory");
    if (attributes.type != cudaMemoryTypeDevice || attributes.device != device)
        fail("check live GDN", "expected device memory on the active CUDA device");

    CUdeviceptr base = 0;
    std::size_t bytes = 0;
    const auto status = cuMemGetAddressRange(&base, &bytes, static_cast<CUdeviceptr>(address));
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        if (cuGetErrorString(status, &message) != CUDA_SUCCESS || !message) message = "unknown CUDA driver error";
        fail("query live GDN allocation extent", message);
    }
    if (address < base || address - base > bytes || GdnSnapshot::payload_bytes > bytes - (address - base))
        fail("check live GDN", "device allocation is too small");
}

enum class Mode { seal, tags, restored };
constexpr unsigned different = 1u;
constexpr unsigned bad_tag = 2u;

template<Mode mode>
__global__ void verify(const uint4* snapshot, const uint4* peer, std::uint64_t* tags,
                       unsigned* status, unsigned stripes, unsigned base_rows, unsigned extra) {
    const unsigned stripe = blockIdx.x * warps_per_block + threadIdx.x / lanes;
    if (stripe >= stripes) return;  // entire surplus warp
    const unsigned lane = threadIdx.x % lanes;

    // Distribute whole 512-byte rows for coalesced warp loads.
    // The first stripes get one extra row when necessary.
    const unsigned begin = stripe * base_rows + (stripe < extra ? stripe : extra);
    const unsigned end = begin + base_rows + (stripe < extra);
    unsigned lo = 0x811c9dc5u ^ (stripe * 0x9e3779b9u + lane);
    unsigned hi = 0x9e3779b9u ^ (stripe + lane * 0x85ebca6bu);
    unsigned diff = 0;
    for (unsigned row = begin; row < end; ++row) {
        const unsigned at = row * lanes + lane;
        const auto a = snapshot[at];
        // Two reversible 32-bit folds per lane; the tag is only a local
        // integrity check, never a substitute for the exact comparison.
        lo = (((lo ^ a.x) * 0x01000193u) ^ a.y) * 0x85ebca6bu;
        hi = (((hi ^ a.z) * 0x85ebca6bu) ^ a.w) * 0x01000193u;
        if constexpr (mode != Mode::tags) {
            const auto b = peer[at];
            diff |= (a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w);
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    lo = __reduce_xor_sync(mask, lo);
    hi = __reduce_xor_sync(mask, hi);
    unsigned verdict = 0;
    if constexpr (mode != Mode::tags) {
        if (__any_sync(mask, diff != 0)) verdict |= different;
    }
    if (lane == 0) {
        const auto tag = (std::uint64_t{hi} << 32) | lo;
        if constexpr (mode == Mode::seal) tags[stripe] = tag;
        else if (tags[stripe] != tag) verdict |= bad_tag;
        if (verdict) atomicOr(status, verdict);
    }
}

template<Mode mode>
unsigned inspect(Region region, const void* peer, Pending& pending) {
    auto* status = region.status();
    check(cudaMemsetAsync(status, 0, sizeof(unsigned), nullptr), "clear device verdict");
    const auto shape = region.shape;
    const unsigned blocks = (shape.stripes + warps_per_block - 1) / warps_per_block;
    verify<mode><<<blocks, lanes * warps_per_block>>>(static_cast<const uint4*>(region.data),
        static_cast<const uint4*>(peer), region.tags(), status, shape.stripes,
        shape.rows / shape.stripes, shape.rows % shape.stripes);
    check(cudaGetLastError(), "launch device verifier");
    // The D2D copy (if any), verifier and D2H verdict all use this default
    // stream. Stream order fences the copy; the synchronous read fences the
    // verifier without a payload readback or a second host synchronization.
    unsigned result = 0;
    check(cudaMemcpy(&result, status, sizeof(result), cudaMemcpyDeviceToHost), "read device verdict");
    pending.drained();
    return result;
}

template<Mode mode>
unsigned inspect_only(Region region, const void* peer = nullptr) {
    Pending pending;
    return inspect<mode>(region, peer, pending);
}

unsigned capture(Region region, const void* live) {
    Pending pending;
    check(cudaMemcpyAsync(region.data, live, region.shape.payload(), cudaMemcpyDeviceToDevice, nullptr),
          "copy live GDN to snapshot");
    return inspect<Mode::seal>(region, live, pending);
}

unsigned restore_to(Region region, void* live) {
    Pending pending;
    check(cudaMemcpyAsync(live, region.data, region.shape.payload(), cudaMemcpyDeviceToDevice, nullptr),
          "copy snapshot to live GDN");
    return inspect<Mode::restored>(region, live, pending);
}

void require_clean(unsigned verdict, const char* operation) {
    switch (verdict) {
    case 0: return;
    case different: fail(operation, "exact byte comparison failed");
    case bad_tag: fail(operation, "source integrity tag mismatch");
    case different | bad_tag: fail(operation, "exact byte comparison and source integrity tag failed");
    default: fail(operation, "invalid device verdict");
    }
}

__global__ void flip_bit(unsigned char* byte) {
    *byte ^= 1u;
}

void flip_last(void* buffer, std::size_t bytes) {
    Pending pending;
    flip_bit<<<1, 1>>>(static_cast<unsigned char*>(buffer) + bytes - 1);
    check(cudaGetLastError(), "launch self-test corruption control");
    check(cudaStreamSynchronize(nullptr), "fence self-test corruption control");
    pending.drained();
}

void expect_test(unsigned verdict, unsigned expected, const char* control) {
    if (verdict != expected) fail("device verifier self-test", control);
}

} // namespace

GdnSnapshot::GdnSnapshot(const void* live) : storage_(nullptr), device_(sm86_device()) {
    require_live(live, device_);
    check(cudaDeviceSynchronize(), "fence live GDN before capture");
    require_headroom(storage_bytes);
    Allocation allocation(device_, storage_bytes);
    require_headroom(0);
    require_clean(capture({allocation.get(), production}, live), "capture");
    storage_ = allocation.release();
}

GdnSnapshot::~GdnSnapshot() noexcept { free_on_device(storage_, device_); }

void GdnSnapshot::validate() const {
    require_owner(device_);
    require_clean(inspect_only<Mode::tags>({storage_, production}), "prewrite validation");
}

void GdnSnapshot::restore(void* live) const {
    require_owner(device_);
    require_live(live, device_);
    check(cudaDeviceSynchronize(), "fence live GDN before restore");
    require_clean(restore_to({storage_, production}, live), "restore");
}

void GdnSnapshot::self_test() {
    const int device = sm86_device();
    // Use both production stripe widths and a partial final block. In
    // particular, the last payload byte is in lane 31 of the ninth stripe.
    constexpr Geometry shape{64, 9};
    require_headroom(shape.storage() + 2 * shape.payload());
    Allocation sealed(device, shape.storage());
    Allocation live(device, 2 * shape.payload());
    require_headroom(0);
    const Region region{sealed.get(), shape};
    auto* source = static_cast<unsigned char*>(live.get());
    auto* destination = source + shape.payload();
    {
        Pending pending;
        check(cudaMemsetAsync(source, 0xa5, shape.payload(), nullptr), "seed self-test source");
        check(cudaMemsetAsync(destination, 0x3c, shape.payload(), nullptr), "seed self-test destination");
        check(cudaStreamSynchronize(nullptr), "fence self-test seed");
        pending.drained();
    }
    expect_test(capture(region, source), 0, "known-good capture rejected");
    expect_test(inspect_only<Mode::tags>(region), 0, "known-good seal rejected");
    expect_test(restore_to(region, destination), 0, "known-good restore rejected");

    flip_last(destination, shape.payload());
    expect_test(inspect_only<Mode::seal>(region, destination), different, "capture missed a last-lane mismatch");
    expect_test(inspect_only<Mode::restored>(region, destination), different, "restore missed a dirty last lane");
    flip_last(region.data, shape.payload());  // exact equality, but the original seal no longer matches
    expect_test(inspect_only<Mode::tags>(region), bad_tag, "prewrite check missed corrupted source");
    expect_test(inspect_only<Mode::restored>(region, destination), bad_tag, "restore accepted an equal, corrupted source");
    flip_last(destination, shape.payload());
    expect_test(inspect_only<Mode::restored>(region, destination), different | bad_tag,
                "restore missed simultaneous copy and integrity errors");
    flip_last(region.data, shape.payload());
    flip_last(region.tags(), shape.tag_bytes());
    expect_test(inspect_only<Mode::tags>(region), bad_tag, "prewrite check missed a corrupted tag");
}

} // namespace infer
