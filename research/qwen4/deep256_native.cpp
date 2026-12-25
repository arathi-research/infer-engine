#include "deep256_native.hpp"

#include <strata/kernels/cvec.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace replay31 {
namespace {
using namespace strata::core;

constexpr int64_t split = 20'017;
constexpr size_t request_tokens = 20'050;
constexpr int64_t context = 262'144;

void require(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}

void checked(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error("native replay CUDA failure");
}

cudaError_t drain() {
    conversation_checkpoint_join();
    conversation_park_join();
    return cudaDeviceSynchronize();
}

// Keep the host image alive through the completion fence even if a transfer
// throws. An unsuccessful fence is fatal to the worker, never a retry signal.
struct Transfer {
    bool active = true;
    ~Transfer() { if (active) (void)drain(); }
    void finish(bool ok) {
        checked(drain());
        active = false;
        if (!ok) throw std::runtime_error("native snapshot transfer failed");
    }
};

auto shape(const ModelGeometry& g) {
    return std::tie(g.n_embd, g.n_layers, g.qsa_interval, g.n_vocab,
                    g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv,
                    g.ssm_conv_channels, g.ssm_value_dim, g.n_head, g.n_head_kv,
                    g.head_dim, g.n_rot, g.idx_q_heads, g.idx_key_dim, g.idx_block,
                    g.idx_top_k, g.hc, g.hc_lr, g.n_expert, g.n_expert_used, g.n_ff,
                    g.n_ff_shexp, g.family);
}

// Inspect every snapshot-bearing allocation, including cross-component and
// partial overlaps. Leave page tables, RoPE tables and prefill scratch intact.
class Storage {
    struct Range { uintptr_t start, end; };
    std::array<Range, 2 + 8 * kCompiledGeometry.n_qsa_layers() + 5> ranges;
    size_t count = 0;
    int device = -1;

    void add(const void* ptr, size_t bytes) {
        const auto start = reinterpret_cast<uintptr_t>(ptr);
        require(ptr && bytes && bytes <= UINTPTR_MAX - start, "invalid snapshot extent");
        const auto end = start + bytes;
        for (size_t i = 0; i < count; ++i)
            require(end <= ranges[i].start || start >= ranges[i].end, "aliased snapshot storage");
        cudaPointerAttributes attributes{};
        checked(cudaPointerGetAttributes(&attributes, ptr));
        require(attributes.type == cudaMemoryTypeDevice && attributes.device == device,
                "foreign snapshot allocation");
        ranges[count++] = {start, end};
    }

    void layer(const QsaState& q, const ModelGeometry& g, const ConversationStateSizes& state, bool main) {
        const int64_t pages = context / strata::kernels::qsa_real_shapes().page_size;
        require(q.max_cells == context && q.kv_mode == 0 && q.kv_elastic == -1 &&
                q.n_pages == pages && q.n_slots == pages && !q.kv_q4 && !q.kv_rot &&
                q.kv_hybrid == main && q.kv_int8 != main, "unsupported native KV layout");
        std::array<uint64_t, 5> sizes{};
        std::string error;
        require(conversation_kv_part_sizes(q, g, context, main, sizes, error), "invalid KV allocation sizes");
        add(q.k_q, sizes[0]);
        add(q.k_scale, sizes[2]);
        if (main) {
            add(q.v_q4, sizes[1]);
            add(q.idx_tail, state.tail);
            add(q.idx_dead, state.dead);
            add(q.idx_block_pos, state.block_pos);
            require(q.idx_pooled == q.idx_pooled_allocation && sizes[4] <= q.idx_pooled_allocation_bytes,
                    "invalid pooled index extent");
            add(q.idx_pooled, q.idx_pooled_allocation_bytes);
        } else {
            add(q.v_q, sizes[1]);
            add(q.v_scale, sizes[3]);
        }
        add(q.page_table, pages * sizeof(int32_t));
        // Strata's mode-zero save reads physical pages directly. Establish the
        // logical order rather than inferring it from equal page counts.
        std::array<int32_t, 1024> table;
        for (int64_t first = 0; first < pages;) {
            const int64_t n = std::min<int64_t>(pages - first, table.size());
            checked(cudaMemcpy(table.data(), q.page_table + first, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int64_t j = 0; j < n; ++j)
                require(table[j] == first + j, "nonidentity KV page table");
            first += n;
        }
    }

public:
    Storage() { checked(cudaGetDevice(&device)); }

    size_t inspect(const NativeSession& native, const Key& key, const ConversationView& live) {
        const auto& g = native.geometry;
        const auto& s = native.session;
        const auto& draft = native.mtp.kv_state();
        require(shape(g) == shape(kCompiledGeometry) && s.max_cells == context &&
                s.layer_lo == key.layer_lo && s.layer_hi == key.layer_hi && s.k == g.n_expert_used &&
                s.qsa_ord0 == 0 && s.qsa_alloc == g.n_qsa_layers() && s.qsa_states &&
                s.gdn_ord0 == 0 && s.gdn_alloc == g.n_gdn_layers() && native.mtp.device() == device &&
                native.mtp.ple_session() == &s && !native.mtp.cell_floor_enabled() &&
                native.mtp.first_needed() == 0, "unsupported native session");
        ConversationStateSizes state;
        std::string error;
        require(conversation_session_sizes(g, s, state, error), "invalid running state");
        add(s.gdn_state, state.gdn);
        add(s.ple_hist, state.ple);
        for (int64_t i = 0; i < s.qsa_alloc; ++i) layer(s.qsa_states[i], g, state, true);
        layer(draft, g, state, false);
        size_t peak = 0;
        require(conversation_snapshot_capture_bytes({}, live, s, g, draft, peak, error) && peak,
                "invalid capture estimate");
        return peak;
    }
};

void validate(const SavedConversation& image, const NativeSession& native) {
    std::string error;
    require(conversation_snapshot_validate(image, native.session, native.geometry, native.mtp.kv_state(), error),
            "incompatible native snapshot");
}

SavedConversation capture(const NativeSession& native, const ConversationView& live, size_t admitted) {
    SavedConversation image;
    std::string error;
    Transfer transfer;
    transfer.finish(conversation_snapshot_save(image, live, native.session, native.geometry,
                                               native.mtp.kv_state(), error));
    require(image.bytes() <= admitted, "capture exceeded admission");
    validate(image, native);
    return image;
}

// Plan against the admitted host image before touching any destination. Each
// run gets a witness at its last valid byte, distinct even on all-zero state.
class Reset {
    struct Run { uint8_t* dst; size_t bytes; uint8_t poison; };
    static constexpr size_t per_part = 1 + kCompiledGeometry.n_head_kv;
    std::array<Run, 2 + kCompiledGeometry.n_qsa_layers() * (3 * per_part + 4) + 4 * per_part> runs;
    size_t count = 0;

    void add(void* dst, size_t bytes, uint8_t last) {
        runs[count++] = {static_cast<uint8_t*>(dst), bytes, static_cast<uint8_t>(~last)};
    }

    void part(void* dst, const ConversationBuffer& src, size_t offset, size_t bytes) {
        if (!bytes) return;
        uint8_t last;
        require(src.read(&last, offset + bytes - 1, 1), "missing reset witness");
        add(static_cast<uint8_t*>(dst) + offset, bytes, last);
    }

    void cells(void* dst, const ConversationBuffer& src, const ConversationKv& kv) {
        // Physical [page][head][cell]: the last page has padding after EACH
        // head's valid cells. Never clear that padding or any later page.
        const size_t stride = src.size() / (kv.cells * kv.heads);
        const size_t remainder = split % kv.page_size;
        const size_t full = (split - remainder) * kv.heads * stride;
        part(dst, src, 0, full);
        for (int64_t h = 0; h < kv.heads; ++h)
            part(dst, src, full + h * kv.page_size * stride, remainder * stride);
    }

public:
    Reset(const NativeSession& native, const SavedConversation& image) {
        const auto& s = native.session;
        const auto& live = image.live;
        add(s.gdn_state, live.gdn.size(), live.gdn.back());
        add(s.ple_hist, live.ple.size(), live.ple.back());
        const size_t row = native.geometry.idx_key_dim * sizeof(float);
        const size_t tail = (native.geometry.idx_block - 1) * row;
        const size_t occupied = (split % native.geometry.idx_block) * row;
        for (size_t i = 0; i < image.kv.size(); ++i) {
            const bool draft = i + 1 == image.kv.size();
            const auto& q = draft ? native.mtp.kv_state() : s.qsa_states[i];
            const auto& kv = image.kv[i];
            cells(q.k_q, kv.k, kv);
            cells(q.k_scale, kv.k_scale, kv);
            if (draft) {
                cells(q.v_q, kv.v, kv);
                cells(q.v_scale, kv.v_scale, kv);
            } else {
                cells(q.v_q4, kv.v, kv);
                part(q.idx_pooled, kv.pooled, 0, kv.pooled.size()); // includes moving spare
                if (occupied) add(q.idx_tail, occupied, live.tails[i * tail + occupied - 1]);
                add(q.idx_dead, row, live.dead[(i + 1) * row - 1]);
                add(q.idx_block_pos, sizeof(int32_t), live.block_pos[(i + 1) * sizeof(int32_t) - 1]);
            }
        }
    }

    void apply(SessionState& s) const {
        s.ple_prev[0] = s.ple_prev[1] = -1;
        for (size_t i = 0; i < count; ++i) {
            const auto& run = runs[i];
            checked(cudaMemsetAsync(run.dst, run.poison, run.bytes, nullptr));
        }
        checked(drain());
        for (size_t i = 0; i < count; ++i) {
            const auto& run = runs[i];
            uint8_t actual;
            checked(cudaMemcpy(&actual, run.dst + run.bytes - 1, 1, cudaMemcpyDeviceToHost));
            require(actual == run.poison, "missing native reset witness");
        }
    }
};

// A preflight rejection must also discard the worker, but no cursor changes
// are visible on the successful path until both images have been admitted.
struct Cursors {
    const NativeSession& native;
    bool published = false;
    void invalidate() const { native.next = native.draft_end = -1; }
    ~Cursors() { if (!published) invalidate(); }
};

std::optional<Difference> ple_difference(const SessionState& session, const Key& key) {
    for (size_t i = 0; i < 2; ++i) {
        const size_t pos = key.ids.size() - 2 + i;
        const auto* actual = reinterpret_cast<const uint8_t*>(&session.ple_prev[i]);
        const auto* expected = reinterpret_cast<const uint8_t*>(&key.ids[pos]);
        for (size_t j = 0; j < sizeof(int32_t); ++j)
            if (actual[j] != expected[j]) return Difference{"ple_prev", -1, pos, j};
    }
    return std::nullopt;
}
} // namespace

std::optional<Difference> native_split(SplitMode mode, Key frozen, std::span<const int32_t> frozen_request,
                                       const NativeSession& native, const strata::core::ConversationView& live,
                                       ImageLimits limits, std::optional<Checkpoint>& evidence) {
    Cursors cursors{native};
    require(mode == SplitMode::capture || mode == SplitMode::restore, "invalid split mode");
    require(!evidence, "occupied evidence slot");
    validate_key(frozen);
    require(native.binding == frozen && frozen.ids.size() == split && frozen_request.size() == request_tokens &&
            std::ranges::equal(native.request, frozen_request) &&
            std::equal(frozen.ids.begin(), frozen.ids.end(), frozen_request.begin()) &&
            frozen_request[split] == frozen.draft_next &&
            std::ranges::all_of(frozen_request.subspan(split),
                                [](int32_t id) { return id >= 0 && id < kCompiledGeometry.n_vocab; }),
            "native request binding mismatch");
    require(&native.next != &native.draft_end && native.next == split && native.draft_end == split &&
            native.draft_lookahead == frozen.draft_next && live.ids == frozen.ids &&
            live.images.empty() && live.checkpoints.empty() && live.cvec && !strata::kernels::cvec().loaded(),
            "wrong native split");
    // Background errors are log-only in the pinned implementation. Joining
    // alone does not turn those paths into verifiable host captures.
    for (const char* flag : {"STRATA_PARK_ASYNC", "STRATA_CKPT_ASYNC", "STRATA_PARK_VRAM_MIB",
                             "STRATA_CKPT_VRAM_SLOTS", "STRATA_CKPT_GATHER", "STRATA_CKPT_REREAD"})
        require(!std::getenv(flag), "unsupported native snapshot option");
    checked(drain());
    require(!ple_difference(native.session, frozen), "source PLE history mismatch");
    // Same view, allocations and zero reuse: the two independent captures
    // have identical peak estimates. Admit both before allocating either.
    const size_t peak = Storage{}.inspect(native, frozen, live);
    const size_t images = mode == SplitMode::restore ? 2 : 1;
    require(peak <= limits.per_image && peak <= limits.combined / images, "native images over budget");
    evidence.emplace(std::move(frozen), capture(native, live, peak), limits.per_image);
    if (mode == SplitMode::restore) {
        const auto& image = evidence->get(native.binding, limits.per_image);
        const Reset reset(native, image); // capture already validated this same restore target
        std::string error;
        Transfer transfer;
        cursors.invalidate();
        reset.apply(native.session);
        transfer.finish(conversation_snapshot_restore(image, native.session, native.geometry,
                                                      native.mtp.kv_state(), error) == ConversationRestore::restored);
        if (auto difference = ple_difference(native.session, native.binding)) return difference;
        if (auto difference = compare(image, capture(native, live, peak))) return difference;
        native.next = native.draft_end = split;
    }
    cursors.published = true;
    return std::nullopt;
}

} // namespace replay31
