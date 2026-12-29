#include "routes.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using infer::RouteWindow;

void require(bool ok) {
    if (!ok) throw std::runtime_error("unexpected expert route evidence");
}

template <class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid expert route evidence accepted");
}

using Table = std::array<std::int32_t, 40 * 256>;

Table placement() {
    Table slots;
    slots.fill(-1);
    int next = 0;
    for (int i = 1; i < 40 * 256; i += 2) slots[i] = next++;
    return slots;
}

// Four repeated hits and four repeated misses per token; host destinations
// grouped by expert rather than token. The last active id can be 255.
struct Layer {
    std::int64_t index, width, k = 8;
    std::int32_t ids[64]{}, dst[32]{}, tok[32]{}, counts[3]{};
    RouteWindow::Counters after;
    RouteWindow::Plan plan{64, 4, false, counts, dst, tok};

    Layer(int layer, int rows, RouteWindow::Counters before, int base = 0)
        : index(layer), width(rows), after(before) {
        after.hits += rows * 4;
        after.cpu_rows += rows * 4;
        after.cpu_jobs += 4;
        counts[0] = 4;
        counts[1] = rows * 4;
        for (int t = 0; t < rows; ++t) {
            for (int r = 0; r < 8; ++r) ids[t * 8 + r] = base + r;
            for (int j = 0; j < 4; ++j) {
                dst[j * rows + t] = t * 8 + j * 2 + 1;
                tok[j * rows + t] = t;
            }
        }
    }

    void send(RouteWindow& window) const {
        window.record(index, width, k, ids, after, plan);
    }
};

void valid_windows(const Table& slots) {
    RouteWindow window(slots, 5120);
    rejects([&] { window.finish(); });
    const auto large = std::int64_t{1} << 34;
    RouteWindow::Counters counters{large, large, large, 0, 0};
    for (int width : {8, 2, 1}) {
        window.start(counters);
        rejects([&] { window.start(counters); });
        for (int l = 0; l < 40; ++l) {
            Layer layer(l, width, counters, width == 8 ? 0 : (l % 2) * 248);
            if (width != 8) {
                layer.plan.device_hits_only = true;
                layer.counts[2] = 7;  // stale mapped data is NOT the device plan
                layer.plan.dst = nullptr;
            }
            layer.send(window);
            counters = layer.after;
        }
        auto words = window.finish();
        require(words.size() == static_cast<std::size_t>(width * 40 * 8));
        for (int l = 0; l < 40; ++l) {
            const int base = width == 8 ? 0 : (l % 2) * 248;
            for (int t = 0; t < width; ++t)
                for (int r = 0; r < 8; ++r)
                    require(words[(l * width + t) * 8 + r] == base + r + (r % 2) * 256);
        }
        rejects([&] { window.finish(); });
    }
    window.start(counters);
    rejects([&] { window.finish(); });  // cannot reuse the previous window
}

void single_processor_layers(const Table& slots) {
    RouteWindow window(slots, 5120);
    RouteWindow::Counters counters{};
    window.start(counters);
    std::int32_t ids[64], dst[64], tok[64];
    for (int l = 0; l < 40; ++l) {
        const bool gpu = l % 2;
        for (int i = 0; i < 64; ++i) {
            ids[i] = 128 + i * 2 + gpu;
            dst[i] = i;
            tok[i] = i / 8;
        }
        const int jobs = gpu ? 0 : 64;
        const int hits = 64 - jobs;
        counters.hits += hits;
        counters.cpu_rows += jobs;
        counters.cpu_jobs += jobs;
        const std::int32_t counts[]{hits, hits, 0};
        window.record(l, 8, 8, ids, counters, {64, jobs, false, counts, dst, tok});
    }
    const auto words = window.finish();
    for (int l = 0; l < 40; ++l)
        for (int i = 0; i < 64; ++i)
            require(words[l * 64 + i] == 128 + i * 2 + (l % 2) * 257);
}

// Surround one bad callback with valid ones; its failure must stay latched.
template <class Change> void invalid(const Table& slots, Change change) {
    RouteWindow window(slots, 5120);
    RouteWindow::Counters counters{};
    window.start(counters);
    for (int l = 0; l < 40; ++l) {
        Layer layer(l, 2, counters);
        if (l == 17) change(layer);
        layer.send(window);
        counters = layer.after;
    }
    rejects([&] { window.finish(); });
}

void invalid_windows(Table& slots) {
    invalid(slots, [](Layer& x) { x.ids[0] = -1; });
    invalid(slots, [](Layer& x) { x.ids[0] = 256; });
    invalid(slots, [](Layer& x) { x.ids[0] = x.ids[2]; });
    invalid(slots, [](Layer& x) { x.index = -1; });
    invalid(slots, [](Layer& x) { --x.index; });
    invalid(slots, [](Layer& x) { ++x.index; });
    invalid(slots, [](Layer& x) { x.width = 0; });
    invalid(slots, [](Layer& x) { x.width = std::numeric_limits<std::int64_t>::max(); });
    invalid(slots, [](Layer& x) { x.k = 7; });
    invalid(slots, [](Layer& x) { x.plan.capacity = 15; });
    invalid(slots, [](Layer& x) { x.plan.cpu_jobs = 8; });
    invalid(slots, [](Layer& x) { x.plan.device_hits_only = true; --x.after.hits; });
    invalid(slots, [](Layer& x) { x.plan.device_hits_only = true; --x.after.cpu_rows; });
    invalid(slots, [](Layer& x) { x.after.cpu_jobs = 0; });
    invalid(slots, [](Layer& x) { ++x.after.offloaded; });
    invalid(slots, [](Layer& x) { ++x.after.skipped; });
    invalid(slots, [](Layer& x) { x.counts[2] = 1; });
    invalid(slots, [](Layer& x) { x.counts[1] = 0; });
    invalid(slots, [](Layer& x) { x.dst[0] = 0; });  // CPU row in GPU plan
    invalid(slots, [](Layer& x) { x.dst[0] = x.dst[2]; });
    invalid(slots, [](Layer& x) { x.dst[0] = 16; });
    invalid(slots, [](Layer& x) { x.tok[0] = 1; });
    for (int bad : {-2, 5120}) {
        slots[17 * 256 + 1] = bad;
        invalid(slots, [](Layer&) {});
    }
}

void boundaries(const Table& slots) {
    for (int layers : {39, 40, 41}) {
        RouteWindow window(slots, 5120);
        RouteWindow::Counters counters{};
        window.start(counters);
        for (int l = 0; l < layers; ++l) {
            // Even if its own counts are consistent, a single shorter layer is invalid.
            Layer layer(l, layers == 40 && l == 20 ? 1 : 8, counters);
            layer.send(window);
            counters = layer.after;
        }
        rejects([&] { window.finish(); });
    }
}
}  // namespace

int main() {
    try {
        auto slots = placement();
        valid_windows(slots);
        single_processor_layers(slots);
        boundaries(slots);
        invalid_windows(slots);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
