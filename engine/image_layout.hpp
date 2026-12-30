#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace infer::image_detail {

struct Carve {
    std::size_t lo, hi, qsa_first, qsa_count, gdn_first, gdn_count;
    bool operator==(const Carve&) const = default;
};

enum class Format { k8v4 };
struct Shape {
    Format format;
    Carve carve;
    std::size_t cells, page_cells, kv_heads;
    std::array<std::size_t, 3> kv_row_bytes;  // key codes, key scales, value blocks (with FP16 scales)
    std::size_t gdn_row_bytes, ple_bytes, index_block, index_row_bytes;
    bool operator==(const Shape&) const = default;
};

struct Stamp {
    std::uint64_t generation;
    std::int64_t next;
    Shape shape;
    bool operator==(const Stamp&) const = default;
};

enum class Part { gdn, ple, ple_previous, ple_token, key, key_scale, value, pooled, dead, tail, block_pos };
enum class Placement { host, device_gdn };
struct Range {
    Part part;
    std::size_t layer, target, packed, bytes;
};

inline bool add(std::size_t& total, std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - total) return false;
    total += bytes;
    return true;
}

inline bool product(std::size_t& bytes, std::initializer_list<std::size_t> factors) {
    bytes = 1;
    for (const auto n : factors) {
        if (n && bytes > std::numeric_limits<std::size_t>::max() / n) return false;
        bytes *= n;
    }
    return true;
}

class Layout {
public:
    static std::optional<Layout> make(const Stamp&, std::size_t cap, Placement = Placement::host);
    std::size_t bytes() const noexcept { return bytes_; }

    // Only defined sequence bytes, in logical order. K8V4 pools are
    // [identity page][head][cell][row bytes]. Whole pages are contiguous;
    // on the last page, later cells of one head are padding, not the next head.
    template<class Visit> bool visit(Visit&& visit) const {
        std::size_t packed = 0;
        const auto emit = [&](Part part, std::size_t layer, std::size_t at, std::size_t bytes) {
            if (!bytes) return true;
            const Range range{part, layer, at, packed, bytes};
            packed += bytes;
            return visit(range);
        };
        if (!emit(Part::gdn, 0, 0, gdn_) || !emit(Part::ple, 0, 0, shape_.ple_bytes) ||
            !emit(Part::ple_previous, 0, 0, 2 * sizeof(std::int32_t)) ||
            !emit(Part::ple_token, 0, 0, sizeof(std::int32_t))) return false;
        constexpr std::array parts{Part::key, Part::key_scale, Part::value};
        for (std::size_t layer = shape_.carve.qsa_first; layer != shape_.carve.qsa_first + shape_.carve.qsa_count;
             ++layer) {
            for (std::size_t i = 0; i < parts.size(); ++i) {
                const auto row = shape_.kv_row_bytes[i];
                const auto full = full_rows_ * row;
                if (!emit(parts[i], layer, 0, full)) return false;
                if (partial_cells_) {
                    const auto stride = shape_.page_cells * row;
                    for (std::size_t head = 0; head < shape_.kv_heads; ++head)
                        if (!emit(parts[i], layer, full + head * stride, partial_cells_ * row)) return false;
                }
            }
            if (!emit(Part::pooled, layer, 0, pooled_) ||
                !emit(Part::dead, layer, 0, shape_.index_row_bytes) ||
                !emit(Part::tail, layer, 0, tail_) ||
                !emit(Part::block_pos, layer, 0, block_pos_)) return false;
        }
        return true;
    }

private:
    Shape shape_{};
    std::size_t full_rows_ = 0, partial_cells_ = 0, gdn_ = 0, pooled_ = 0, tail_ = 0, block_pos_ = 0, bytes_ = 0;
};

inline std::optional<Layout> Layout::make(const Stamp& stamp, std::size_t cap, Placement placement) {
    const auto& s = stamp.shape;
    const auto& c = s.carve;
    if (stamp.generation == 0 || stamp.next <= 0 || static_cast<std::uint64_t>(stamp.next) > s.cells ||
        (placement != Placement::host && placement != Placement::device_gdn) ||
        s.format != Format::k8v4 || c.hi <= c.lo || c.qsa_first > c.lo || c.gdn_first != c.lo - c.qsa_first ||
        c.qsa_count == 0 || c.qsa_count >= c.hi - c.lo || c.gdn_count != c.hi - c.lo - c.qsa_count ||
        !s.page_cells || !s.kv_heads || !s.gdn_row_bytes || !s.ple_bytes || s.index_block < 2 || !s.index_row_bytes)
        return std::nullopt;

    Layout layout;
    layout.shape_ = s;
    const auto next = static_cast<std::size_t>(stamp.next);
    layout.partial_cells_ = next % s.page_cells;
    const auto complete = next / s.index_block;
    layout.block_pos_ = complete ? sizeof(std::int32_t) : 0;  // not written before the first finished block
    std::size_t gdn;
    if (!product(layout.full_rows_, {next - layout.partial_cells_, s.kv_heads}) ||
        !product(gdn, {c.gdn_count, s.gdn_row_bytes}) ||
        // Completed blocks plus the moving spare. Only the current block's partial RAW rows remain live.
        !product(layout.pooled_, {complete + 1, s.index_row_bytes}) ||
        !product(layout.tail_, {next % s.index_block, s.index_row_bytes})) return std::nullopt;
    layout.gdn_ = placement == Placement::host ? gdn : 0;

    std::size_t per_layer = layout.pooled_;
    if (!add(per_layer, layout.tail_) || !add(per_layer, layout.block_pos_) || !add(per_layer, s.index_row_bytes))
        return std::nullopt;
    const auto pages = next / s.page_cells + (layout.partial_cells_ != 0);
    for (const auto row : s.kv_row_bytes) {
        std::size_t extent, packed;
        // The padded device offset must fit as well as the smaller packed byte count.
        if (!row || !product(extent, {pages, s.kv_heads, s.page_cells, row}) ||
            !product(packed, {next, s.kv_heads, row}) || !add(per_layer, packed)) return std::nullopt;
    }
    if (!product(layout.bytes_, {c.qsa_count, per_layer}) || !add(layout.bytes_, layout.gdn_) ||
        !add(layout.bytes_, s.ple_bytes) || !add(layout.bytes_, 3 * sizeof(std::int32_t)) || layout.bytes_ > cap)
        return std::nullopt;
    return layout;
}

// Word-wise, non-cryptographic integrity tag for immutable, process-local
// storage. An edit to one payload byte changes one word of the reversible fold.
inline std::uint64_t checksum(std::span<const std::byte> bytes) noexcept {
    std::uint64_t hash = UINT64_C(0xcbf29ce484222325);
    constexpr std::uint64_t prime = UINT64_C(0x100000001b3);
    while (bytes.size() >= sizeof(hash)) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data(), sizeof(word));
        hash = (hash ^ word) * prime;
        bytes = bytes.subspan(sizeof(word));
    }
    for (const auto b : bytes) hash = (hash ^ std::to_integer<unsigned>(b)) * prime;
    return hash;
}

enum class Restore { restored, incompatible, transfer_failed };

// Backends complete each read before returning. A readback of *every* defined
// range must succeed after the writes are fenced; checking the source alone
// cannot detect an omitted destination write. Incompatible never calls I/O.
template<class Prewrite, class Write, class Fence, class Read>
Restore restore(const Stamp& expected, const Stamp& stored, std::span<const std::byte> bytes, std::uint64_t check,
                Placement placement, Prewrite&& prewrite, Write&& write, Fence&& fence, Read&& read) {
    if (!(stored == expected)) return Restore::incompatible;
    const auto layout = Layout::make(expected, bytes.size(), placement);
    if (!layout || layout->bytes() != bytes.size() || checksum(bytes) != check) return Restore::incompatible;
    if (!prewrite() || !fence() ||
        !layout->visit([&](Range r) { return write(r, bytes.subspan(r.packed, r.bytes)); }) || !fence())
        return Restore::transfer_failed;
    std::array<std::byte, 64 * 1024> scratch;
    const bool match = layout->visit([&](Range r) {
        for (std::size_t at = 0; at < r.bytes;) {
            const auto part = std::span(scratch).first(std::min(scratch.size(), r.bytes - at));
            if (!read(r, at, part) || std::memcmp(part.data(), bytes.data() + r.packed + at, part.size()) != 0)
                return false;
            at += part.size();
        }
        return true;
    });
    return match && fence() ? Restore::restored : Restore::transfer_failed;
}

template<class Write, class Fence, class Read>
Restore restore(const Stamp& expected, const Stamp& stored, std::span<const std::byte> bytes, std::uint64_t check,
                Write&& write, Fence&& fence, Read&& read) {
    return restore(expected, stored, bytes, check, Placement::host, [] { return true; },
                   std::forward<Write>(write), std::forward<Fence>(fence), std::forward<Read>(read));
}

} // namespace infer::image_detail
