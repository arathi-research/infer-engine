#include "deep256_adaptive_trace.hpp"

#include <cassert>
#include <utility>
#include <vector>

namespace witness = deep256_adaptive_trace;

int main(int argc, char** argv) {
    assert(argc == 3);
    const std::string mode = argv[1], routes = argv[2];
    witness::Trace trace(routes.c_str());
    std::array<int32_t, witness::pairs> map;
    for (int i = 0; i < witness::pairs; ++i) map[i] = i < witness::slots ? i : -1;
    if (mode == "readback_failed") trace.pre(false, 0, map.data());
    if (mode == "readback_mismatch") trace.pre(true, 1, map.data());
    trace.record("INIT", 1, witness::layers, witness::experts, witness::slots, 2, 4,
                 witness::bits(0.7f), witness::bits(1.5f), witness::cap, 1);
    trace.array("SLOTS", [&](int i) { return map[i]; });
    trace.array("RAM", [](int i) { return int(i >= witness::slots || i == 0); });
    trace.array("PIN", [](int i) { return int(i == 1); });
    trace.array("USAGE", [](int i) { return witness::bits(i == 7 ? 1.0f : 0.0f); });

    auto* out = std::fopen(routes.c_str(), "a");
    assert(out);
    auto verify = [&](int width, int omit = 0) {
        trace.pre(true, 0, map.data());
        const int groups = width > 8 ? 2 : 1;
        const int calls = witness::layers * groups;
        for (int i = 0; i < calls; ++i) {
            if (i + omit >= calls) break;
            const int rows = groups == 2 ? width / 2 : width;
            assert(std::fprintf(out, "%d %d 8 0 | 0:%d:1 1:%d:1 2:%d:1 3:%d:1 4:%d:1 5:%d:1 6:%d:1 7:%d:1\n",
                                i / groups, rows, rows, rows, rows, rows, rows, rows, rows, rows) > 0);
        }
        trace.window(width, calls, witness::layers * 8 * width, 0);
    };
    for (int width : {1, 2, 3, 4, 5, 6, 12}) {
        const int omit = mode == "empty_routes" ? witness::layers * 2 : mode == "lost_route" && width == 12 ? 1 : 0;
        verify(width, omit);
    }
    trace.ready();
    witness::Round round;
    std::vector<std::pair<int32_t, int32_t>> pending;
    for (int request = 0; request < witness::requests; ++request) {
        trace.request(mode == "cached_request" ? 5 : 0);
        trace.record("DRAIN");
        if (!pending.empty()) {
            assert(round.committed([](int pair) { return pair == 9217; }));
            for (const auto& [in, slot] : pending) map[in] = slot;
            trace.record("APPLY", 1, 0, pending.size());
            pending.clear();
        }
        verify(1);
        trace.decode(request + 1, 1);
        if (request == 3) {
            round.begin(18446744073709551615ULL);
            // Deliberately include a dropped D2H attempt between two retained picks.
            assert(round.select(9400, 9217, 9217, 3.25f, true));
            assert(round.select(9401, 9219, 9219, 2.5f, true));
            assert(round.select(9402, 9221, 9221, 2.0f, false));
            assert(round.keep(9400, 9217, 3.25f));
            assert(round.keep(9402, 9221, 2.0f));
            map[9217] = map[9221] = -1;
            pending = {{9400, mode == "wrong_slot" ? 9218 : 9217}, {9402, 9221}};
            round.publish(trace, request + 1, pending, map.data());
        }
        trace.end(300, 320, 0, pending.size());
    }
    trace.complete();
    assert(std::fclose(out) == 0);
}
