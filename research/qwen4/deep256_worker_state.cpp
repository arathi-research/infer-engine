#include "deep256_worker_state.hpp"
#include "deep256_worker_io.hpp"

#include <strata/core/conversation_cache.hpp>
#include <strata/kernels/kv_q4.hpp>
#include <strata/kernels/kv_q8.hpp>
#include <strata/kernels/ngram.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <stdexcept>
#include <unistd.h>

namespace replay31 {
namespace {
using namespace strata::core;
namespace kernels = strata::kernels;
constexpr auto& g = kCompiledGeometry;
constexpr size_t split = 20'017, batch = 256;
constexpr size_t block = g.idx_block, index_bytes = g.idx_key_dim * sizeof(float);
constexpr size_t heads = g.n_head_kv, key = g.head_dim;
constexpr size_t scale = key / kernels::KV_Q8_GROUP * sizeof(uint16_t);
constexpr size_t recurrence = g.ssm_state_size * g.ssm_value_dim * sizeof(float);
constexpr size_t convolution = g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);
constexpr size_t ple_bytes = kernels::NG_HIST * kernels::NG_HC_DIM * sizeof(float);
static_assert(g.n_layers == 40 && block == 4 && heads == 2 && key == 256 && index_bytes == 512);

void require(bool valid) {
    if (!valid) throw std::invalid_argument("invalid replay capture extent");
}

void send(int fd, const uint8_t* bytes, size_t count) {
    while (count) {
        const ssize_t sent = ::write(fd, bytes, count);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) throw std::runtime_error("replay capture write failed");
        bytes += sent;
        count -= sent;
    }
}

void send(int fd, std::string_view text) {
    send(fd, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

// Record sizes are fixed by the admitted geometry, never read from disk. A
// damaged record must not be attributed to an observed model-state difference.
void record(int fd, const uint8_t* bytes, size_t count) {
    send(fd, sha256(bytes, count));
    send(fd, bytes, count);
}

// Mirror compare(): token first, then head. Read through the segment directory,
// never touching the invalid cells after *either* head in the final page.
void cells(int fd, const ConversationBuffer& src, size_t stride, size_t page) {
    require(stride && stride <= key && src.size() == ((split + page - 1) / page) * page * heads * stride);
    std::array<uint8_t, batch * heads * key> rows;
    for (size_t first = 0; first < split; first += batch) {
        const size_t count = std::min(batch, split - first);
        auto* dst = rows.data();
        for (size_t t = first; t < first + count; ++t) {
            for (size_t h = 0; h < heads; ++h) {
                const size_t at = ((t / page * heads + h) * page + t % page) * stride;
                require(src.read(dst, at, stride));
                dst += stride;
            }
        }
        record(fd, rows.data(), count * heads * stride);
    }
}

// Include the moving spare. Only a record crossing a segment boundary
// needs staging; the usual fresh image streams directly from its buffer.
void pooled_rows(int fd, const ConversationBuffer& src) {
    constexpr size_t chunk = batch * index_bytes;
    for (size_t at = 0; at < src.size(); at += chunk) {
        const size_t count = std::min(chunk, src.size() - at);
        if (src.visit(at, count, [&](const uint8_t* p, size_t n, size_t) {
                if (n != count) return false;
                record(fd, p, n);
                return true;
            })) continue;
        std::array<uint8_t, chunk> rows;
        require(src.read(rows.data(), at, count));
        record(fd, rows.data(), count);
    }
}

void stream(int fd, const SavedConversation& image) {
    const auto& live = image.live;
    const auto& request = input();
    const size_t page = kernels::qsa_real_shapes().page_size;
    constexpr size_t main = g.n_qsa_layers();
    constexpr size_t tail = (block - 1) * index_bytes;
    constexpr size_t pooled = (split / block + 1) * index_bytes;
    require(captures() && request.ids.size() == 20'050 && live.ids.size() == split &&
            std::equal(live.ids.begin(), live.ids.end(), request.ids.begin()) &&
            image.layer_lo == 0 && image.layer_hi == g.n_layers && image.kv.size() == main + 1 &&
            live.gdn.size() == g.n_gdn_layers() * (recurrence + convolution) && live.ple.size() == ple_bytes &&
            live.tails.size() == main * tail && live.dead.size() == main * index_bytes &&
            live.block_pos.size() == main * sizeof(int32_t) && page > 0);
    send(fd, "replay31-state-v1 " + request.arm + " " + request.worker + "\n");

    size_t state = 0, q = 0;
    for (int64_t layer = 0; layer <= g.n_layers; ++layer) {
        const bool draft = layer == g.n_layers;
        if (!draft && !is_qsa_layer(g, layer)) {
            record(fd, live.gdn.data() + state, recurrence);
            record(fd, live.gdn.data() + state + recurrence, convolution);
            state += recurrence + convolution;
            continue;
        }
        const auto& kv = image.kv[q];
        require(kv.page_size == int64_t(page) && kv.heads == g.n_head_kv && kv.head_dim == g.head_dim &&
                kv.cells == int64_t((split + page - 1) / page * page) &&
                kv.format == (draft ? kernels::kKvInt8 : kernels::kKvHybrid) &&
                kv.idx_dim == g.idx_key_dim && kv.pooled_rows == (draft ? 0 : int64_t(split / block + 1)) &&
                kv.pooled.size() == (draft ? 0 : pooled));
        cells(fd, kv.k, key, page);
        cells(fd, kv.v, draft ? key : kernels::kv_q4_bytes_per_head(g.head_dim), page);
        cells(fd, kv.k_scale, scale, page);
        if (draft) {
            cells(fd, kv.v_scale, scale, page);
            break;
        }
        require(kv.v_scale.empty());  // Q4 scales are in the V blocks.
        pooled_rows(fd, kv.pooled);
        record(fd, live.tails.data() + q * tail, (split % block) * index_bytes);
        record(fd, live.dead.data() + q * index_bytes, index_bytes);
        record(fd, live.block_pos.data() + q * sizeof(int32_t), sizeof(int32_t));
        ++q;
    }
    record(fd, live.ple.data(), ple_bytes);
}
} // namespace

void write_capture(const strata::core::SavedConversation& image) {
    constexpr auto name = "capture.bin";
    const int fd = open_private(name);
    try {
        stream(fd, image);
    } catch (...) {
        abort_private(fd, name);
        throw;
    }
    finish_private(fd, name);
}

} // namespace replay31
