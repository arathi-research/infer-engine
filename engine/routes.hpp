#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace infer {

// One q4_lite verifier window. This records the dispatcher's assignments, not
// kernel launches. The immutable slot table is the same one uploaded at init.
class RouteWindow {
public:
    struct Counters {
        std::int64_t hits, cpu_rows, cpu_jobs, offloaded, skipped;
    };
    struct Plan {
        std::int64_t capacity;
        std::int32_t cpu_jobs;
        bool device_hits_only;
        const std::int32_t *counts, *dst, *tok;
    };

    RouteWindow(std::span<const std::int32_t> residency, std::int64_t slots)
        : residency_(residency), slots_(slots) {
        if (residency.size() != layers * experts || slots < 0 || slots > layers * experts)
            throw std::runtime_error("invalid expert route geometry");
    }

    bool active() const noexcept { return active_; }

    void start(Counters before) {
        if (active_ || before.hits < 0 || before.cpu_rows < 0 || before.cpu_jobs < 0 ||
            before.offloaded || before.skipped)
            throw std::runtime_error("invalid expert route window start");
        previous_ = before;
        next_ = width_ = 0;
        active_ = true;
    }

    // Called after successful pool work. Latch any discrepancy until the verifier
    // has finished all callbacks, including those after the first bad layer.
    void record(std::int64_t layer, std::int64_t width, std::int64_t k, const std::int32_t* ids,
                Counters after, Plan plan) noexcept {
        if (!active_ || next_ < 0) return;
        const auto expected = next_;
        next_ = -1;
        if (layer != expected || layer >= layers || width < 1 || width > max_width ||
            (layer && width != width_) || k != ranks || !ids || plan.capacity < width * ranks) return;
        width_ = width;
        const auto n = width * ranks;
        std::bitset<experts> distinct;
        std::bitset<max_width * ranks> gpu;
        std::int64_t groups = 0, jobs = 0;
        for (std::int64_t t = 0; t < width; ++t) {
            std::bitset<experts> seen;
            for (std::int64_t r = 0; r < ranks; ++r) {
                const auto i = t * ranks + r;
                const auto id = ids[i];
                if (id < 0 || id >= experts || seen[id]) return;
                seen[id] = true;
                const auto slot = residency_[layer * experts + id];
                if (slot < -1 || slot >= slots_) return;
                const bool hit = slot >= 0;
                if (!distinct[id]) {
                    distinct[id] = true;
                    if (hit) ++groups;
                    else ++jobs;
                }
                gpu[i] = hit;
                words_[layer * n + i] = static_cast<std::uint16_t>(id + (hit ? 256 : 0));
            }
        }
        const auto hits = static_cast<std::int64_t>(gpu.count());
        if (!advanced(previous_.hits, after.hits, hits) ||
            !advanced(previous_.cpu_rows, after.cpu_rows, n - hits) ||
            !advanced(previous_.cpu_jobs, after.cpu_jobs, jobs) || plan.cpu_jobs != jobs ||
            after.offloaded || after.skipped) return;
        // Only a host-built plan publishes these mapped fields. For device hits
        // they may still describe a previous layer: use the pool deltas above.
        if (!plan.device_hits_only) {
            if (!plan.counts || !plan.dst || !plan.tok || plan.counts[0] != groups ||
                plan.counts[1] != hits || plan.counts[2] != 0) return;
            for (std::int64_t j = 0; j < hits; ++j) {
                const auto i = plan.dst[j];
                if (i < 0 || i >= n || !gpu[i] || plan.tok[j] != i / ranks) return;
                gpu[i] = false;
            }
        }
        previous_ = after;
        next_ = layer + 1;
    }

    void check() const {
        if (!active_ || next_ != layers) throw std::runtime_error("invalid or incomplete expert route window");
    }

    std::span<const std::uint16_t> finish() {
        check();
        active_ = false;
        return {words_.data(), static_cast<std::size_t>(layers * width_ * ranks)};
    }

private:
    static constexpr std::int64_t layers = 40, experts = 256, ranks = 8, max_width = 8;
    static bool advanced(std::int64_t before, std::int64_t after, std::int64_t by) noexcept {
        return after >= before && after - before == by;
    }

    std::span<const std::int32_t> residency_;
    std::int64_t slots_;
    std::array<std::uint16_t, layers * max_width * ranks> words_;
    Counters previous_{};
    std::int64_t next_ = 0, width_ = 0;
    bool active_ = false;
};

}  // namespace infer
