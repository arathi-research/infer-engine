#include "first_profile.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using infer::FirstMeter;
using infer::FirstProfile;
using Counters = FirstMeter::Counters;

static_assert(noexcept(std::declval<FirstMeter&>().record(0, 1, 8, Counters{}, 0)));

void require(bool ok) {
    if (!ok) throw std::runtime_error("unexpected first profile evidence");
}

template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid first profile evidence accepted");
}

void layers(FirstMeter& meter, Counters& counts, int width, int rows, int jobs, std::int64_t ns,
            int end = 40, int start = 0) {
    for (int l = start; l < end; ++l) {
        counts.hits += width * 8 - rows;
        counts.cpu_rows += rows;
        counts.cpu_jobs += jobs;
        meter.record(l, width, 8, counts, ns);
    }
}

void valid_windows() {
    FirstMeter meter;
    FirstProfile profile{
        .slots = 8192, .run_ns = 6000, .doorbell_ns = 3000, .commit_ns = 1000,
        .wait_ns = 500, .wait_calls = 2, .reset_ns = 250,
    };
    constexpr auto big = std::int64_t{1} << 62;
    Counters counts{big, big, big, 7, 11};
    for (int i = 0; i < 2; ++i) {
        meter.begin(profile, 8, counts);
        layers(meter, counts, 8, 24, 3, 19);  // each of three CPU experts serves all eight tokens
        meter.end();
    }
    // Unmeasured work may advance native counters between bindings.
    counts.hits += 5;
    counts.cpu_rows += 3;
    counts.cpu_jobs += 3;
    meter.begin(profile, 1, counts);
    layers(meter, counts, 1, 0, 0, 0);  // all-hit prompt tail, no CPU work
    meter.end();
    meter.begin(profile, 3, counts);
    layers(meter, counts, 3, 24, 8, 25);  // all CPU
    meter.end();

    require(profile.windows == 4 && profile.calls == 160 && profile.cpu_jobs == 560 &&
            profile.cpu_rows == 2880 && profile.gpu_rows == 3520 && profile.dispatch_ns == 2520 &&
            profile.widths == std::array<std::uint64_t, 8>{1, 0, 1, 0, 0, 0, 0, 2});
    require(profile.slots == 8192 && profile.run_ns == 6000 && profile.doorbell_ns == 3000 &&
            profile.commit_ns == 1000 && profile.wait_ns == 500 && profile.wait_calls == 2 &&
            profile.reset_ns == 250);
    rejects([&] { meter.end(); });
}

void invalid_callbacks() {
    constexpr Counters before{3, 5, 7, 9, 11};
    constexpr Counters after{11, 13, 11, 9, 11};
    constexpr auto max = std::numeric_limits<std::int64_t>::max();
    struct Observation {
        std::int64_t layer, width, ranks, ns;
        Counters counts;
    };
    const Observation bad[] = {
        {1, 2, 8, 1, after},                        // out-of-order layer
        {0, 1, 8, 1, after},                        // width differs from begin
        {0, 2, max, 1, after},                      // wrong top-k
        {0, 2, 8, -1, after},                       // negative duration
        {0, 2, 8, 1, {11, 13, 11, 10, 11}},         // PCIe/peer offload
        {0, 2, 8, 1, {11, 13, 11, 9, 12}},          // tail skip
        {0, 2, 8, 1, {-1, 13, 11, 9, 11}},          // counter rollback
        {0, 2, 8, 1, {11, 13, 6, 9, 11}},          // job counter rollback
        {0, 2, 8, 1, {11, 4, 11, 9, 11}},          // row counter rollback
        {0, 2, 8, 1, {max, 13, 11, 9, 11}},         // hit overflow relative to the window
        {0, 2, 8, 1, {11, 12, 11, 9, 11}},         // missing routed row
        {0, 2, 8, 1, {11, 13, 16, 9, 11}},         // more CPU jobs than CPU rows
        {0, 2, 8, 1, {11, 13, 10, 9, 11}},         // too few jobs for the actual width
    };
    FirstMeter meter;
    for (const auto& b : bad) {
        FirstProfile profile;
        meter.begin(profile, 2, before);
        meter.record(b.layer, b.width, b.ranks, b.counts, b.ns);
        auto counts = after;
        layers(meter, counts, 2, 8, 4, 1, 40, 1);
        rejects([&] { meter.end(); });
        require(!meter.active() && profile.calls == 0 && profile.cpu_rows == 0 && profile.dispatch_ns == 0);
    }
}

void binding_and_order() {
    FirstMeter meter;
    FirstProfile profile;
    for (int width : {0, -1, 9}) rejects([&] { meter.begin(profile, width, {}); });
    rejects([&] { meter.begin(profile, 1, {0, 0, 0, 0, -1}); });
    require(!meter.active());

    for (int n : {39, 41}) {
        Counters counts{};
        meter.begin(profile, 1, counts);
        layers(meter, counts, 1, 8, 8, 1, n);
        rejects([&] { meter.end(); });
        require(!meter.active() && profile.windows == 0);
    }

    Counters counts{};
    meter.begin(profile, 2, counts);
    meter.record(0, 2, 8, {16, 0, 0, 0, 0}, 1);
    meter.record(0, 2, 8, {32, 0, 0, 0, 0}, 1);  // duplicate, even with plausible totals
    Counters after_first{16, 0, 0, 0, 0};
    layers(meter, after_first, 2, 0, 0, 1, 40, 1);  // continuing correctly cannot clear the error
    rejects([&] { meter.end(); });
    require(!meter.active() && profile.gpu_rows == 0);

    meter.begin(profile, 1, counts);
    layers(meter, counts, 1, 0, 0, 1, 8);
    meter.discard();
    require(!meter.active() && profile.windows == 0 && profile.dispatch_ns == 0);
    FirstProfile other;
    meter.begin(other, 1, counts);
    rejects([&] { meter.begin(profile, 1, counts); });
    layers(meter, counts, 1, 8, 8, 1);
    meter.end();
    meter.record(40, 1, 8, counts, 1);
    require(!meter.active() && other.cpu_jobs == 320 && other.dispatch_ns == 40 && profile.windows == 0);
}

void overflow() {
    constexpr auto signed_max = std::numeric_limits<std::int64_t>::max();
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    FirstMeter meter;
    FirstProfile profile;
    Counters counts{};
    meter.begin(profile, 1, counts);
    for (int l = 0; l < 40; ++l) {
        counts.hits += 8;
        meter.record(l, 1, 8, counts, l < 2 ? signed_max : l == 2 ? 1 : 0);
    }
    meter.end();
    require(profile.dispatch_ns == max && profile.windows == 1);

    meter.begin(profile, 1, counts);
    layers(meter, counts, 1, 0, 0, 1);
    rejects([&] { meter.end(); });
    require(!meter.active() && profile.dispatch_ns == max && profile.windows == 1 &&
            profile.widths[0] == 1 && profile.calls == 40 && profile.gpu_rows == 320);

    FirstProfile other;
    meter.begin(other, 1, counts);
    layers(meter, counts, 1, 0, 0, signed_max);
    rejects([&] { meter.end(); });
    require(!meter.active() && other.dispatch_ns == 0 && other.calls == 0);

    other.widths[7] = max;
    meter.begin(other, 8, counts);
    layers(meter, counts, 8, 32, 4, 1);
    rejects([&] { meter.end(); });
    require(!meter.active() && other.widths[7] == max && other.windows == 0 && other.cpu_rows == 0);
}
}  // namespace

int main() {
    try {
        valid_windows();
        invalid_callbacks();
        binding_and_order();
        overflow();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
