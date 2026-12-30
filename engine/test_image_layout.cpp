#include "image_layout.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace infer::image_detail;

constexpr Shape shape{Format::k8v4, {3, 7, 1, 2, 2, 2}, 12, 4, 2, {2, 1, 3}, 13, 16, 4, 3};
constexpr Stamp stamp{7, 5, shape};
constexpr std::byte poison{0xff};
using Arena = std::array<std::array<std::array<std::byte, 80>, 11>, 3>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

auto buffer(Arena& arena, Range r) {
    return std::span(arena[r.layer][static_cast<std::size_t>(r.part)]).subspan(r.target, r.bytes);
}

Arena make_source() {
    Arena arena;
    for (std::size_t l = 0; l < arena.size(); ++l)
        for (std::size_t p = 0; p < arena[l].size(); ++p)
            for (std::size_t i = 0; i < arena[l][p].size(); ++i)
                arena[l][p][i] = std::byte(1 + ((31 * l + 11 * p + 7 * i) % 253));
    return arena;
}

Arena make_dirty() {
    Arena arena;
    for (auto& layer : arena)
        for (auto& part : layer) part.fill(poison);
    return arena;
}

std::vector<std::byte> capture(Arena& source, const Stamp& meta) {
    const auto layout = Layout::make(meta, 1024);
    require(layout.has_value(), "valid layout refused");
    std::vector<std::byte> payload(layout->bytes());
    layout->visit([&](Range r) {
        std::ranges::copy(buffer(source, r), payload.data() + r.packed);
        return true;
    });
    return payload;
}

// Independent fixture oracle: page size four and two heads. The second page
// starts at physical row eight; its other head starts at physical row twelve.
bool live_byte(std::size_t layer, Part part, std::size_t i, std::size_t next) {
    if (layer == 0) {
        switch (part) {
        case Part::gdn: return i < 26;  // two complete recurrence + convolution rows
        case Part::ple: return i < 16;
        case Part::ple_previous: return i < 8;
        case Part::ple_token: return i < 4;
        default: return false;
        }
    }
    switch (part) {
    case Part::key:
    case Part::key_scale:
    case Part::value: {
        const auto row = i / (part == Part::key ? 2 : part == Part::key_scale ? 1 : 3);
        const auto token = (row / 8) * 4 + row % 4;
        return token < next;
    }
    case Part::pooled: return i < (next >= 4 ? 6 : 3);  // complete blocks plus the spare
    case Part::dead: return i < 3;
    case Part::tail: return next != 4 && i < 3;  // fixture prefixes 1, 4 and 5
    case Part::block_pos: return next >= 4 && i < 4;
    default: return false;
    }
}

void check_arena(const Arena& source, const Arena& result, std::size_t next) {
    for (std::size_t l = 0; l < result.size(); ++l)
        for (std::size_t p = 0; p < result[l].size(); ++p)
            for (std::size_t i = 0; i < result[l][p].size(); ++i) {
                const bool live = live_byte(l, static_cast<Part>(p), i, next);
                require(result[l][p][i] == (live ? source[l][p][i] : poison),
                        live ? "restore missed a defined byte" : "restore touched undefined padding");
            }
}

enum class Fault { none, write, skipped_write, read, fence };
Restore load(Arena& arena, const Stamp& expected, const Stamp& stored, std::span<const std::byte> payload,
             std::uint64_t check, Fault fault = Fault::none, int* calls = nullptr) {
    int fences = 0;
    return restore(expected, stored, payload, check,
        [&](Range r, std::span<const std::byte> from) {
            if (calls) ++*calls;
            if (r.part == Part::key_scale && fault == Fault::write) return false;
            if (r.part != Part::key_scale || fault != Fault::skipped_write)
                std::ranges::copy(from, buffer(arena, r).begin());
            return true;
        },
        [&] {
            if (calls) ++*calls;
            return ++fences != 2 || fault != Fault::fence;
        },
        [&](Range r, std::size_t at, std::span<std::byte> into) {
            if (calls) ++*calls;
            if (r.part == Part::pooled && fault == Fault::read) return false;
            std::ranges::copy(buffer(arena, r).subspan(at, into.size()), into.begin());
            return true;
        });
}

void round_trips() {
    auto source = make_source();
    for (const int next : {1, 4, 5}) {
        const Stamp meta{stamp.generation, next, shape};
        const auto payload = capture(source, meta);
        auto dest = make_dirty();
        require(load(dest, meta, meta, payload, checksum(payload)) == Restore::restored, "dirty destination rejected");
        check_arena(source, dest, next);
        require(capture(dest, meta) == payload, "undefined bytes changed the capture");
    }
    const auto payload = capture(source, stamp);
    for (const auto fault : {Fault::write, Fault::skipped_write, Fault::read, Fault::fence}) {
        auto dest = make_dirty();
        require(load(dest, stamp, stamp, payload, checksum(payload), fault) == Restore::transfer_failed,
                "failed transfer/readback was published");
    }
}

void compact_device_layout() {
    auto source = make_source();
    const auto full = Layout::make(stamp, 1024);
    const auto compact = Layout::make(stamp, 1024, Placement::device_gdn);
    require(full && compact && full->bytes() == compact->bytes() + 26, "wrong partition charge");
    require(Layout::make(stamp, compact->bytes(), Placement::device_gdn).has_value(), "compact exact cap rejected");
    require(!Layout::make(stamp, compact->bytes() - 1, Placement::device_gdn), "compact under-cap accepted");
    require(!Layout::make(stamp, 1024, static_cast<Placement>(2)), "unknown placement accepted");

    std::vector<std::byte> payload(compact->bytes());
    std::size_t offset = 0;
    require(compact->visit([&](Range r) {
        require(r.part != Part::gdn && r.packed == offset, "compact range has a hole or GDN shadow");
        offset += r.bytes;
        std::ranges::copy(buffer(source, r), payload.data() + r.packed);
        return true;
    }) && offset == payload.size(), "compact packed length differs");

    auto dest = make_dirty();
    int prewrites = 0, writes = 0;
    const auto load_compact = [&](bool allow, std::span<const std::byte> data, std::uint64_t check) {
        return restore(stamp, stamp, data, check, Placement::device_gdn,
            [&] { ++prewrites; return allow; },
            [&](Range r, std::span<const std::byte> from) {
                ++writes;
                std::ranges::copy(from, buffer(dest, r).begin());
                return true;
            },
            [] { return true; },
            [&](Range r, std::size_t at, std::span<std::byte> into) {
                std::ranges::copy(buffer(dest, r).subspan(at, into.size()), into.begin());
                return true;
            });
    };
    const auto check = checksum(payload);
    require(load_compact(false, payload, check) == Restore::transfer_failed && prewrites == 1 && writes == 0 &&
            dest == make_dirty(), "failed device prewrite touched destination");
    prewrites = 0;
    require(load_compact(true, std::span(payload).first(payload.size() - 1), check) == Restore::incompatible &&
            prewrites == 0 && writes == 0 && dest == make_dirty(), "bad compact image reached device prewrite");
    require(load_compact(true, payload, check) == Restore::restored && prewrites == 1, "compact restore failed");
    for (std::size_t l = 0; l < dest.size(); ++l)
        for (std::size_t p = 0; p < dest[l].size(); ++p)
            for (std::size_t i = 0; i < dest[l][p].size(); ++i) {
                const auto part = static_cast<Part>(p);
                const bool live = part != Part::gdn && live_byte(l, part, i, stamp.next);
                require(dest[l][p][i] == (live ? source[l][p][i] : poison), "compact restore touched wrong byte");
            }
}

void invalid_images() {
    auto source = make_source();
    auto payload = capture(source, stamp);
    const auto check = checksum(payload);
    const auto rejects = [&](const Stamp& expected, std::span<const std::byte> data) {
        auto dest = make_dirty();
        int calls = 0;
        require(load(dest, expected, stamp, data, check, Fault::none, &calls) == Restore::incompatible,
                "invalid image accepted");
        require(calls == 0 && dest == make_dirty(), "invalid image touched the destination");
    };
    rejects(stamp, std::span(payload).first(payload.size() - 1));
    payload.push_back(std::byte{});
    rejects(stamp, payload);
    payload.pop_back();
    payload[payload.size() / 2] ^= std::byte{1};
    rejects(stamp, payload);
    payload[payload.size() / 2] ^= std::byte{1};

    auto other = stamp;
    ++other.generation;
    rejects(other, payload);
    other = stamp;
    ++other.next;
    rejects(other, payload);
    other = stamp;
    ++other.shape.carve.lo;
    ++other.shape.carve.hi;
    ++other.shape.carve.qsa_first;
    rejects(other, payload);
    other = stamp;
    ++other.shape.cells;  // same payload dimensions, different context capacity
    rejects(other, payload);
    other = stamp;
    other.shape.format = static_cast<Format>(1);
    rejects(other, payload);

    require(Layout::make(stamp, payload.size()).has_value(), "exact byte cap rejected");
    require(!Layout::make(stamp, payload.size() - 1), "under-budget capture accepted");
    other = stamp;
    other.shape.page_cells = std::numeric_limits<std::size_t>::max();
    require(!Layout::make(other, std::numeric_limits<std::size_t>::max()), "device offset overflow accepted");
    other = stamp;
    other.shape.ple_bytes = std::numeric_limits<std::size_t>::max();
    require(!Layout::make(other, std::numeric_limits<std::size_t>::max()), "packed byte overflow accepted");
}
} // namespace

int main() {
    round_trips();
    compact_device_layout();
    invalid_images();
    std::cout << "session image layout tests passed\n";
}
