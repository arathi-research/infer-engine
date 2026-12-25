#include "deep256_checkpoint.hpp"

#include <strata/kernels/kv_q8.hpp>
#include <strata/kernels/kv_q4.hpp>
#include <strata/kernels/ngram.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace replay31 {
namespace {
using strata::core::ConversationBuffer;
using strata::core::ConversationKv;
using strata::core::SavedConversation;
namespace kernels = strata::kernels;

// Same field order as Strata's conversation_state.cpp geometry_key. Select
// q4_lite at compile time for both the bridge and the CPU-only adapter.
constexpr auto& g = strata::core::kCompiledGeometry;
static_assert(g.n_layers == 40 && g.n_embd == 2048 && g.n_expert == 256);
constexpr std::array<int64_t, 18> native_geometry{
    g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
    g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
    g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
    g.hc, g.hc_lr, g.n_expert, g.n_ff};
constexpr size_t block = g.idx_block;
constexpr size_t ple_bytes = kernels::NG_HIST * kernels::NG_HC_DIM * sizeof(float);
constexpr size_t max_tokens = 262144;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

bool token(int32_t id) { return id >= 0 && id < g.n_vocab; }

void identity(const Key& key) {
    require(!key.owner.empty() && !key.model.empty() && !key.draft.empty() &&
            !key.render.empty() && key.layout == "k8v4" && key.generation && token(key.draft_next),
            "invalid checkpoint identity");
}

void history(const std::vector<int32_t>& ids) {
    require(!ids.empty() && ids.size() <= max_tokens && std::all_of(ids.begin(), ids.end(), token),
            "invalid checkpoint history");
}

struct Part {
    const char* name;
    ConversationBuffer ConversationKv::*buffer;
    size_t stride; // bytes per head per cell, including inline Q4 scales
};

struct Layout {
    size_t tokens, page, heads, key, value, scale, index, recurrence, convolution;

    std::array<Part, 4> parts(bool draft) const {
        return {{
            {draft ? "draft_k" : "k", &ConversationKv::k, key},
            {draft ? "draft_v" : "v", &ConversationKv::v, draft ? key : value},
            {draft ? "draft_k_scale" : "k_scale", &ConversationKv::k_scale, scale},
            {"draft_v_scale", &ConversationKv::v_scale, draft ? scale : 0},
        }};
    }
};

Layout layout(const SavedConversation& image) {
    // CPU fixtures can reduce dimensions, never enlarge them. Bound every factor
    // before arithmetic, even if both input images have the same corrupt shape.
    for (size_t i = 0; i < native_geometry.size(); ++i)
        require(image.geometry[i] > 0 && image.geometry[i] <= native_geometry[i],
                "invalid checkpoint geometry");
    const auto& [embd, layers, interval, state, kh, vh, taps, channels, values,
                 queries, heads, width, iq, index, hc, rank, experts, ff] = image.geometry;
    require(embd == g.n_embd && hc == g.hc && rank == g.hc_lr && experts == g.n_expert && ff == g.n_ff &&
            interval == g.qsa_interval && layers % interval == 0 && taps == g.ssm_d_conv &&
            values == state * vh && channels == state * (2 * kh + vh) && vh % kh == 0 &&
            queries % heads == 0 && queries % iq == 0 && width % kernels::KV_Q8_GROUP == 0 &&
            index % 4 == 0 &&
            image.layer_lo == 0 && image.layer_hi == layers, "incompatible checkpoint geometry");
    history(image.live.ids);
    return {image.live.ids.size(), size_t(kernels::qsa_real_shapes().page_size), size_t(heads),
            size_t(width), kernels::kv_q4_bytes_per_head(int(width)),
            size_t(width / kernels::KV_Q8_GROUP) * sizeof(uint16_t), size_t(index) * sizeof(float),
            size_t(state * values) * sizeof(float), size_t(channels * (taps - 1)) * sizeof(float)};
}

void validate(const SavedConversation& image, const Layout& l) {
    const auto& live = image.live;
    const auto detached = [](const auto& pending) { return !pending && pending.use_count() == 0; };
    // Strata sets cvec=true when no vector is loaded. The native bridge
    // excludes loaded vectors; the saved flag alone cannot establish that.
    require(image.cvec && image.checkpoints.empty() && image.stage_images.empty() &&
            live.imgs.empty() && live.stage_parts.empty() && !live.dev_tag &&
            detached(image.pending) && detached(image.live_pending), "unsupported checkpoint state");
    const size_t main = image.layer_hi / g.qsa_interval;
    require(image.kv.size() == main + 1 &&
            live.gdn.size() == (image.layer_hi - main) * (l.recurrence + l.convolution) &&
            live.ple.size() == ple_bytes && live.tails.size() == main * (block - 1) * l.index &&
            live.dead.size() == main * l.index && live.block_pos.size() == main * sizeof(int32_t),
            "invalid running state size");

    const size_t cells = (l.tokens + l.page - 1) / l.page * l.page;
    for (size_t i = 0; i < image.kv.size(); ++i) {
        const auto& kv = image.kv[i];
        const bool draft = i == main;
        const size_t rows = draft ? 0 : l.tokens / block + 1;
        require(!kv.dev_tag && detached(kv.pending) &&
                kv.format == (draft ? kernels::kKvInt8 : kernels::kKvHybrid) &&
                kv.cells == int64_t(cells) && kv.heads == int64_t(l.heads) &&
                kv.head_dim == int64_t(l.key) && kv.page_size == int64_t(l.page) &&
                kv.idx_dim == int64_t(l.index / sizeof(float)) && kv.pooled_rows == int64_t(rows) &&
                kv.pooled.size() == rows * l.index, "invalid checkpoint KV layout");
        for (auto part : l.parts(draft))
            require((kv.*part.buffer).size() == cells * l.heads * part.stride,
                    "invalid checkpoint KV payload size");
    }
}

void budget(const SavedConversation& image, size_t limit) {
    // bytes() includes segment directories and spare capacity, but not the
    // directory of an empty stage_images vector left over from an earlier use.
    const size_t stages = image.stage_images.capacity() * sizeof(SavedConversation);
    require(stages <= limit && image.bytes() <= limit - stages, "checkpoint exceeds image limit");
}

SavedConversation&& admit(const Key& key, SavedConversation& image, size_t limit) {
    identity(key);
    const Layout l = layout(image);
    require(key.geometry == image.geometry && key.layer_lo == image.layer_lo &&
            key.layer_hi == image.layer_hi && key.ids == image.live.ids, "checkpoint key mismatch");
    validate(image, l);
    budget(image, limit);

    // Native zero-base prefill's append_blocks writes both the spare and the
    // last completed block's position. Restore reconstructs the spare from dead.
    // Enforce these invariants only for admission: compare must localize a bad
    // read-back of either field, not reject it as structurally incomparable.
    const size_t spare = l.tokens / block * l.index;
    for (size_t i = 0; i + 1 < image.kv.size(); ++i) {
        const auto* dead = image.live.dead.data() + i * l.index;
        require(image.kv[i].pooled.visit(spare, l.index, [&](const uint8_t* p, size_t n, size_t at) {
            return std::memcmp(p, dead + (at - spare), n) == 0;
        }), "inconsistent spare index key");
        if (l.tokens >= block) {
            int32_t pos;
            std::memcpy(&pos, image.live.block_pos.data() + i * sizeof(pos), sizeof(pos));
            require(pos == int32_t((l.tokens / block - 1) * block), "inconsistent index block position");
        }
    }
    return std::move(image);
}

std::optional<size_t> mismatch(const uint8_t* a, const uint8_t* b, size_t count) {
    if (std::memcmp(a, b, count) == 0) return {};
    return std::mismatch(a, a + count, b).first - a;
}

// Walk mismatched segment boundaries without materializing either payload.
std::optional<size_t> mismatch(const ConversationBuffer& a, const ConversationBuffer& b,
                               size_t offset, size_t count) {
    std::optional<size_t> found;
    const bool complete = a.visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
        return b.visit(at, n, [&](const uint8_t* q, size_t len, size_t start) {
            if (auto byte = mismatch(p + (start - at), q, len)) found = start + *byte;
            return !found;
        });
    });
    require(complete || found, "invalid checkpoint segments");
    return found;
}

std::optional<Difference> cells(const Layout& l, int64_t layer, Part part,
                                const ConversationKv& a, const ConversationKv& b) {
    const auto& left = a.*part.buffer;
    const auto& right = b.*part.buffer;
    const size_t per_page = l.page * l.heads * part.stride;
    // Bulk-compare only whole pages. Revisit at most one page in logical
    // token order: physical [page][head][cell] order puts future cells of
    // head zero before *valid* cells of head one on a partial final page.
    const size_t full = l.tokens / l.page;
    const auto first = mismatch(left, right, 0, full * per_page);
    const size_t page = first ? *first / per_page : full;
    const size_t base = page * l.page;
    for (size_t t = base; t < std::min(base + l.page, l.tokens); ++t) {
        for (size_t h = 0; h < l.heads; ++h) {
            const size_t at = page * per_page + (h * l.page + t - base) * part.stride;
            if (auto pos = mismatch(left, right, at, part.stride))
                return Difference{part.name, layer, t, h * part.stride + (*pos - at)};
        }
    }
    return {};
}

} // namespace

void validate_key(const Key& key) {
    identity(key);
    require(key.geometry == native_geometry && key.layer_lo == 0 && key.layer_hi == g.n_layers,
            "incompatible native checkpoint key");
    history(key.ids);
}

Checkpoint::Checkpoint(Key key, SavedConversation&& image, size_t limit)
    : key_(std::move(key)), image_(admit(key_, image, limit)) {}

const SavedConversation& Checkpoint::get(const Key& key, size_t limit) const {
    require(key == key_, "checkpoint key mismatch");
    budget(image_, limit);
    return image_;
}

std::optional<Difference> compare(const SavedConversation& before, const SavedConversation& after) {
    const Layout l = layout(before);
    const auto& a = before.live;
    const auto& b = after.live;
    require(before.geometry == after.geometry && before.layer_lo == after.layer_lo &&
            before.layer_hi == after.layer_hi && a.ids == b.ids, "incompatible checkpoint histories");
    validate(before, l);
    validate(after, l);

    // gdn_point_at stores each layer's convolution immediately after its
    // recurrence. The compact GDN and QSA ordinals are not model layer IDs.
    size_t q = 0, state = 0;
    for (int64_t layer = 0; layer <= before.layer_hi; ++layer) {
        const bool draft = layer == before.layer_hi;
        if (!draft && !strata::core::is_qsa_layer(g, layer)) {
            if (auto at = mismatch(a.gdn.data() + state, b.gdn.data() + state, l.recurrence))
                return Difference{"gdn", layer, l.tokens, *at};
            state += l.recurrence;
            if (auto at = mismatch(a.gdn.data() + state, b.gdn.data() + state, l.convolution))
                return Difference{"conv", layer, l.tokens, *at};
            state += l.convolution;
            continue;
        }
        const auto& x = before.kv[q];
        const auto& y = after.kv[q];
        for (auto part : l.parts(draft)) {
            if (!part.stride) continue;
            if (auto diff = cells(l, layer, part, x, y)) return diff;
        }
        if (draft) break;
        if (auto at = mismatch(x.pooled, y.pooled, 0, x.pooled.size()))
            return Difference{"pooled", layer, *at / l.index * block, *at % l.index};
        const size_t tail = q * (block - 1) * l.index;
        const size_t start = l.tokens / block * block;
        if (auto at = mismatch(a.tails.data() + tail, b.tails.data() + tail, (l.tokens - start) * l.index))
            return Difference{"tail", layer, start + *at / l.index, *at % l.index};
        // `dead` is the indexer's spare key for the incomplete block. The
        // per-query causal mask itself is derived, not a saved byte array.
        const size_t dead = q * l.index;
        if (auto at = mismatch(a.dead.data() + dead, b.dead.data() + dead, l.index))
            return Difference{"dead", layer, 0, *at};
        if (start) {
            const size_t pos = q * sizeof(int32_t);
            if (auto at = mismatch(a.block_pos.data() + pos, b.block_pos.data() + pos, sizeof(int32_t)))
                return Difference{"block_pos", layer, start - block, *at};
        }
        ++q;
    }
    if (auto at = mismatch(a.ple.data(), b.ple.data(), ple_bytes))
        return Difference{"ple", -1, l.tokens, *at};
    return {};
}

} // namespace replay31
