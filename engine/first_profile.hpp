#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infer {

struct FirstProfile {
    std::uint64_t slots = 0;
    std::uint64_t windows = 0;
    std::uint64_t calls = 0;
    std::uint64_t cpu_jobs = 0;
    std::uint64_t cpu_rows = 0;
    std::uint64_t gpu_rows = 0;
    std::uint64_t run_ns = 0;
    std::uint64_t doorbell_ns = 0;
    std::uint64_t dispatch_ns = 0;
    std::uint64_t commit_ns = 0;
    std::uint64_t wait_ns = 0;
    std::uint64_t wait_calls = 0;
    std::uint64_t reset_ns = 0;
    std::array<std::uint64_t, 8> widths{};
};

// A synchronous q4_lite verifier window. Only the caller binds and publishes;
// the callback does bounded arithmetic and latches discrepancies.
class FirstMeter {
public:
    struct Counters {
        std::int64_t hits, cpu_rows, cpu_jobs, offloaded, skipped;
    };

    FirstMeter() = default;
    FirstMeter(const FirstMeter&) = delete;
    FirstMeter& operator=(const FirstMeter&) = delete;

    bool active() const noexcept { return profile_ != nullptr; }
    void discard() noexcept { profile_ = nullptr; }

    void begin(FirstProfile& profile, int width, Counters before) {
        if (active() || width < 1 || width > max_width || before.hits < 0 || before.cpu_rows < 0 ||
            before.cpu_jobs < 0 || before.offloaded < 0 || before.skipped < 0) {
            throw std::runtime_error("invalid first profile window start");
        }
        initial_ = previous_ = before;
        width_ = width;
        next_layer_ = 0;
        dispatch_ns_ = 0;
        invalid_ = false;
        profile_ = &profile;
    }

    void record(std::int64_t layer, std::int64_t width, std::int64_t k,
                Counters after, std::int64_t dispatch_ns) noexcept {
        if (!active() || invalid_) return;
        if (next_layer_ == layers || layer != next_layer_ || width != width_ || k != ranks ||
            after.hits < previous_.hits || after.cpu_rows < previous_.cpu_rows ||
            after.cpu_jobs < previous_.cpu_jobs || after.offloaded != previous_.offloaded ||
            after.skipped != previous_.skipped || dispatch_ns < 0 ||
            !fits(dispatch_ns_, static_cast<std::uint64_t>(dispatch_ns))) {
            invalid_ = true;
            return;
        }

        const auto hits = after.hits - previous_.hits;
        const auto rows = after.cpu_rows - previous_.cpu_rows;
        const auto jobs = after.cpu_jobs - previous_.cpu_jobs;
        const auto routed = width * ranks;
        // Each token contributes at most one row to a given expert job.
        if (hits > routed || rows != routed - hits || jobs > rows || rows > width * jobs) {
            invalid_ = true;
            return;
        }
        previous_ = after;
        ++next_layer_;
        dispatch_ns_ += static_cast<std::uint64_t>(dispatch_ns);
    }

    void end() {
        auto* profile = std::exchange(profile_, nullptr);
        if (!profile || invalid_ || next_layer_ != layers) {
            throw std::runtime_error("invalid or incomplete first profile window");
        }

        const auto jobs = static_cast<std::uint64_t>(previous_.cpu_jobs - initial_.cpu_jobs);
        const auto rows = static_cast<std::uint64_t>(previous_.cpu_rows - initial_.cpu_rows);
        const auto hits = static_cast<std::uint64_t>(previous_.hits - initial_.hits);
        auto& width_count = profile->widths[static_cast<std::size_t>(width_ - 1)];
        if (!fits(profile->windows, 1) || !fits(width_count, 1) || !fits(profile->calls, layers) ||
            !fits(profile->cpu_jobs, jobs) || !fits(profile->cpu_rows, rows) ||
            !fits(profile->gpu_rows, hits) || !fits(profile->dispatch_ns, dispatch_ns_)) {
            throw std::runtime_error("first profile counter overflow");
        }
        ++profile->windows;
        ++width_count;
        profile->calls += layers;
        profile->cpu_jobs += jobs;
        profile->cpu_rows += rows;
        profile->gpu_rows += hits;
        profile->dispatch_ns += dispatch_ns_;
    }

private:
    static constexpr int layers = 40, ranks = 8, max_width = 8;

    static bool fits(std::uint64_t current, std::uint64_t delta) noexcept {
        return delta <= std::numeric_limits<std::uint64_t>::max() - current;
    }

    FirstProfile* profile_ = nullptr;
    Counters initial_{}, previous_{};
    std::uint64_t dispatch_ns_ = 0;
    int width_ = 0, next_layer_ = 0;
    bool invalid_ = false;
};

}  // namespace infer
