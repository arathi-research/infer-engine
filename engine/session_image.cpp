#include "session_image.hpp"

#include "config.hpp"
#include "gdn_snapshot.hpp"
#include "model.hpp"

#include <strata/core/conversation_memory.hpp>
#include <strata/core/conversation_snapshot.hpp>
#include <strata/kernels/kv_q4.hpp>
#include <strata/kernels/kv_q8.hpp>
#include <strata/kernels/native_qsa_indexer.hpp>

#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infer {
namespace core = strata::core;
namespace kernels = strata::kernels;
namespace {
using namespace image_detail;

static_assert(std::string_view(core::kGeometryName) == "q4_lite");
constexpr std::size_t copy_piece = 4 * 1024 * 1024;
constexpr std::uint64_t host_floor = UINT64_C(8) << 30;
// Charge separately allocated payload and image/control metadata conservatively.
constexpr std::size_t image_overhead = sizeof(SessionImage) + 2 * 4096;

std::optional<Shape> describe(Model& model, std::string& error) {
    const auto& g = model.geometry();
    const auto& s = model.session();
    const auto qsa = kernels::qsa_real_shapes();
    using core::kCompiledGeometry;
    // SDK step Q4 stores use a fixed stride of eight block_q4_0 per head.
    if (!kernels::native_qsa_indexer_enabled() ||
        g.family != kCompiledGeometry.family || g.n_layers != kCompiledGeometry.n_layers ||
        g.qsa_interval != kCompiledGeometry.qsa_interval || g.n_head_kv != qsa.n_head_kv ||
        g.head_dim != qsa.head_dim || g.idx_block != qsa.idx_block || g.idx_key_dim != qsa.idx_dim ||
        g.head_dim % kernels::KV_Q8_GROUP || g.head_dim != 8 * kernels::QK4_0 ||
        s.layer_lo != 0 || s.layer_hi != g.n_layers || s.qsa_ord0 != 0 || s.qsa_alloc != g.n_qsa_layers() ||
        s.gdn_ord0 != 0 || s.gdn_alloc != g.n_gdn_layers() || !s.gdn_state || !s.qsa_states ||
        !s.ple_hist || !s.ple.ready() || s.ple.hist != s.ple_hist || s.ple.prev != s.ple_prev ||
        s.ple.token != &s.ple_token || s.max_cells <= 0 || s.max_cells > max_context) {
        error = "unsupported or inconsistent native session carve";
        return std::nullopt;
    }

    core::ConversationStateSizes running;
    if (!core::conversation_session_sizes(g, s, running, error)) return std::nullopt;
    const auto pages = (s.max_cells + qsa.page_size - 1) / qsa.page_size;
    const auto pooled_rows = s.max_cells / qsa.idx_block + 2;
    for (std::int64_t j = 0; j < s.qsa_alloc; ++j) {
        const auto& st = s.qsa_states[j];
        // SDK mode 0 initializes a permanent identity page table. It is not
        // sequence payload; nothing in this native mode remaps those pages.
        if (!st.kv_hybrid || st.kv_int8 || st.kv_q4 || st.kv_rot || st.kv_mode != 0 || st.kv_elastic != -1 ||
            !st.page_table || st.max_cells != s.max_cells || st.n_pages != pages || st.n_slots != pages ||
            st.idx_pooled_rows != pooled_rows || !st.k_q || !st.k_scale || !st.v_q4 ||
            !st.idx_pooled || !st.idx_dead || !st.idx_tail || !st.idx_block_pos) {
            error = "checkpoint requires fully resident, identity-mapped K8V4 with the native indexer";
            return std::nullopt;
        }
    }
    return Shape{
        Format::k8v4, {0, static_cast<std::size_t>(g.n_layers), 0, static_cast<std::size_t>(s.qsa_alloc),
                            0, static_cast<std::size_t>(s.gdn_alloc)},
        static_cast<std::size_t>(s.max_cells), static_cast<std::size_t>(qsa.page_size),
        static_cast<std::size_t>(g.n_head_kv),
        {static_cast<std::size_t>(g.head_dim), static_cast<std::size_t>(g.head_dim / kernels::KV_Q8_GROUP) * sizeof(std::uint16_t),
         static_cast<std::size_t>(kernels::kv_q4_bytes_per_head(static_cast<int>(g.head_dim)))},
        running.gdn / static_cast<std::size_t>(s.gdn_alloc), running.ple,
        static_cast<std::size_t>(qsa.idx_block), running.dead,
    };
}

bool host_part(Part p) { return p == Part::ple_previous || p == Part::ple_token; }

std::byte* address(core::SessionState& s, Range r) {
    void* ptr = nullptr;
    switch (r.part) {
    case Part::gdn: ptr = s.gdn_state; break;
    case Part::ple: ptr = s.ple_hist; break;
    case Part::ple_previous: ptr = s.ple_prev; break;
    case Part::ple_token: ptr = &s.ple_token; break;
    case Part::key: ptr = s.qsa_states[r.layer].k_q; break;
    case Part::key_scale: ptr = s.qsa_states[r.layer].k_scale; break;
    case Part::value: ptr = s.qsa_states[r.layer].v_q4; break;
    case Part::pooled: ptr = s.qsa_states[r.layer].idx_pooled; break;
    case Part::dead: ptr = s.qsa_states[r.layer].idx_dead; break;
    case Part::tail: ptr = s.qsa_states[r.layer].idx_tail; break;
    case Part::block_pos: ptr = s.qsa_states[r.layer].idx_block_pos; break;
    }
    return static_cast<std::byte*>(ptr) + r.target;
}

struct Transfer {
    cudaError_t status = cudaSuccess;
    std::size_t bytes = 0;

    bool fence() { return (status = cudaDeviceSynchronize()) == cudaSuccess; }

    bool copy(std::byte* dst, const std::byte* src, std::size_t n, cudaMemcpyKind direction, bool host) {
        if (host) {
            std::memcpy(dst, src, n);
            return true;
        }
        for (std::size_t at = 0; at < n;) {
            const auto part = std::min(copy_piece, n - at);
            status = cudaMemcpy(dst + at, src + at, part, direction);
            if (status != cudaSuccess) return false;
            bytes += part;
            at += part;
        }
        return true;
    }
};

bool pressure_allows(std::size_t additional) {
    const auto available = core::available_host_bytes();
    return available && *available >= host_floor + copy_piece && additional <= *available - host_floor - copy_piece;
}

std::runtime_error image_error(const std::string& error) {
    return std::runtime_error("session image: " + error);
}
} // namespace

// A strong reference in each image prevents address reuse from accepting an
// old checkpoint even if a later Model occupies the same address.
struct SessionImage::Owner {};

SessionImage::SessionImage(std::shared_ptr<const Owner> owner, const Stamp& stamp, std::size_t charged_bytes,
                           std::size_t payload_bytes)
    : owner_(std::move(owner)), stamp_(stamp), charged_bytes_(charged_bytes), payload_bytes_(payload_bytes),
      payload_(std::make_unique_for_overwrite<std::byte[]>(payload_bytes)) {}

SessionImages::SessionImages(Model& model, bool device_gdn)
    : model_(model), owner_(std::make_shared<SessionImage::Owner>()), device_(-1), device_gdn_(device_gdn) {
    cudaPointerAttributes attributes{};
    const auto status = cudaPointerGetAttributes(&attributes, model_.session().gdn_state);
    if (status != cudaSuccess) throw image_error(cudaGetErrorString(status));
    if (attributes.type != cudaMemoryTypeDevice) throw image_error("Model state is not device memory");
    device_ = attributes.device;
    if (device_gdn_) {
        std::string error;
        const auto shape = describe(model_, error);
        std::size_t bytes;
        if (!shape || !product(bytes, {shape->carve.gdn_count, shape->gdn_row_bytes}) ||
            bytes != GdnSnapshot::payload_bytes)
            throw image_error("unsupported GDN snapshot size or session layout");
        int current = -1;
        const auto current_status = cudaGetDevice(&current);
        if (current_status != cudaSuccess) throw image_error(cudaGetErrorString(current_status));
        if (current != device_) throw image_error("wrong active CUDA device");
        GdnSnapshot::self_test();
    }
}

std::size_t SessionImages::gdn_device_bytes() const noexcept {
    return resident_gdn_.expired() ? 0 : GdnSnapshot::storage_bytes;
}

std::size_t SessionImages::capture_bytes(std::uint64_t generation, std::int64_t next_position) const {
    if (!usable_) return 0;
    std::string error;
    const auto shape = describe(model_, error);
    if (!shape) return 0;
    std::size_t gdn_bytes;
    if (device_gdn_ && (!product(gdn_bytes, {shape->carve.gdn_count, shape->gdn_row_bytes}) ||
                        gdn_bytes != GdnSnapshot::payload_bytes)) return 0;
    const auto device_bytes = device_gdn_ ? GdnSnapshot::storage_bytes : 0;
    const auto layout = Layout::make({generation, next_position, *shape},
                                     std::numeric_limits<std::size_t>::max() - image_overhead - device_bytes,
                                     device_gdn_ ? Placement::device_gdn : Placement::host);
    return layout ? layout->bytes() + image_overhead + device_bytes : 0;
}

std::shared_ptr<const SessionImage> SessionImages::capture(std::uint64_t generation, std::int64_t next_position,
                                                            std::size_t byte_cap, std::size_t metadata_bytes) {
    transferred_ = gdn_d2d_bytes_ = gdn_status_bytes_ = 0;
    if (!usable_) throw image_error("destination session must be discarded");
    if (device_gdn_ && !resident_gdn_.expired()) return {};
    const auto device_bytes = device_gdn_ ? GdnSnapshot::storage_bytes : 0;
    if (byte_cap < image_overhead + device_bytes) return {};
    std::string error;
    const auto shape = describe(model_, error);
    if (!shape) return {};
    std::size_t gdn_bytes;
    if (device_gdn_ && (!product(gdn_bytes, {shape->carve.gdn_count, shape->gdn_row_bytes}) ||
                        gdn_bytes != GdnSnapshot::payload_bytes)) return {};
    const Stamp stamp{generation, next_position, *shape};
    const auto layout = Layout::make(stamp, byte_cap - image_overhead - device_bytes,
                                     device_gdn_ ? Placement::device_gdn : Placement::host);
    if (!layout) return {};
    const auto charge = layout->bytes() + image_overhead + device_bytes;
    auto host_bytes = layout->bytes() + image_overhead;
    if (!add(host_bytes, metadata_bytes)) return {};

    int current = -1;
    Transfer transfer;
    const auto fail_transfer = [&](const char* reason) {
        usable_ = false;
        return image_error(reason);
    };
    transfer.status = cudaGetDevice(&current);
    if (transfer.status != cudaSuccess) throw fail_transfer(cudaGetErrorString(transfer.status));
    if (current != device_) throw fail_transfer("wrong active CUDA device");
    if (!transfer.fence()) throw fail_transfer(cudaGetErrorString(transfer.status));
    if (!pressure_allows(host_bytes)) return {};

    auto image = std::shared_ptr<SessionImage>(new SessionImage(owner_, stamp, charge, layout->bytes()));
    auto& session = model_.session();
    if (device_gdn_) {
        try {
            image->gdn_ = std::make_shared<GdnSnapshot>(session.gdn_state);
        } catch (...) {
            usable_ = false;
            throw;
        }
    }
    if (!layout->visit([&](Range r) {
            return transfer.copy(image->payload_.get() + r.packed, address(session, r), r.bytes,
                                 cudaMemcpyDeviceToHost, host_part(r.part));
        }) || !transfer.fence()) {
        (void)cudaDeviceSynchronize();
        throw fail_transfer(cudaGetErrorString(transfer.status));
    }
    image->checksum_ = checksum(std::span(image->payload_.get(), image->payload_bytes_));
    if (!pressure_allows(metadata_bytes)) return {};
    transferred_ = transfer.bytes;
    if (device_gdn_) {
        resident_gdn_ = image->gdn_;
        gdn_d2d_bytes_ = GdnSnapshot::payload_bytes;
        gdn_status_bytes_ = sizeof(std::uint32_t);
    }
    return image;
}

ImageRestore SessionImages::restore(const SessionImage& image, std::uint64_t generation, std::int64_t next_position,
                                    std::string* error) {
    transferred_ = gdn_d2d_bytes_ = gdn_status_bytes_ = 0;
    const auto reject = [&](ImageRestore result, const char* message) {
        if (error) *error = message;
        return result;
    };
    if (!usable_) return reject(ImageRestore::discard_session, "destination session must be discarded");
    if (image.owner_ != owner_ || image.generation() != generation || image.next_position() != next_position)
        return reject(ImageRestore::incompatible, "checkpoint owner, generation or position differs");
    std::string why;
    const auto shape = describe(model_, why);
    if (!shape) return reject(ImageRestore::incompatible, why.c_str());
    const Stamp expected{generation, next_position, *shape};
    if (!(expected == image.stamp_)) return reject(ImageRestore::incompatible, "checkpoint layer carve or layout differs");
    if (device_gdn_ != static_cast<bool>(image.gdn_))
        return reject(ImageRestore::incompatible, "checkpoint placement differs");

    Transfer transfer;
    int current = -1;
    transfer.status = cudaGetDevice(&current);
    if (transfer.status != cudaSuccess) {
        usable_ = false;
        return reject(ImageRestore::discard_session, cudaGetErrorString(transfer.status));
    }
    if (current != device_) {
        usable_ = false;
        return reject(ImageRestore::discard_session, "wrong active CUDA device");
    }
    if (!pressure_allows(0)) return reject(ImageRestore::incompatible, "insufficient host memory for restore");
    auto& session = model_.session();
    bool gdn_failed = false;
    const auto result = image_detail::restore(expected, image.stamp_,
        std::span<const std::byte>(image.payload_.get(), image.payload_bytes_), image.checksum_,
        device_gdn_ ? Placement::device_gdn : Placement::host,
        [&] {
            if (!device_gdn_) return true;
            try {
                image.gdn_->validate();
                return true;
            } catch (...) {
                gdn_failed = true;
                return false;
            }
        },
        [&](Range r, std::span<const std::byte> bytes) {
            return transfer.copy(address(session, r), bytes.data(), bytes.size(), cudaMemcpyHostToDevice, host_part(r.part));
        },
        [&] { return transfer.fence(); },
        [&](Range r, std::size_t at, std::span<std::byte> bytes) {
            return transfer.copy(bytes.data(), address(session, r) + at, bytes.size(), cudaMemcpyDeviceToHost,
                                 host_part(r.part));
        });
    if (result == Restore::incompatible) {
        if (device_gdn_) {
            usable_ = false;
            return reject(ImageRestore::discard_session, "checkpoint extent or checksum differs");
        }
        return reject(ImageRestore::incompatible, "checkpoint extent or checksum differs");
    }
    if (result == Restore::transfer_failed) {
        usable_ = false;
        (void)cudaDeviceSynchronize();  // drain earlier H2D copies before releasing the caller's image
        return reject(ImageRestore::discard_session, gdn_failed ? "GDN prewrite validation failed" :
            transfer.status == cudaSuccess ? "checkpoint readback mismatch" : cudaGetErrorString(transfer.status));
    }
    if (device_gdn_) {
        try {
            image.gdn_->restore(session.gdn_state);
        } catch (...) {
            usable_ = false;
            return reject(ImageRestore::discard_session, "GDN restore or verification failed");
        }
        gdn_d2d_bytes_ = GdnSnapshot::payload_bytes;
        gdn_status_bytes_ = 2 * sizeof(std::uint32_t);
    }
    if (error) error->clear();
    transferred_ = transfer.bytes;
    return ImageRestore::restored;
}
} // namespace infer
