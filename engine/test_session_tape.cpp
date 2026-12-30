#include "session_tape.hpp"

#include <array>
#include <stdexcept>
#include <vector>

using namespace infer;

void require(bool ok) { if (!ok) throw std::runtime_error("session tape test failed"); }
template<class F> void rejects(F f) {
    bool caught = false;
    try { f(); } catch (const std::runtime_error&) { caught = true; }
    require(caught);
}
bool equals(std::span<const std::int32_t> a, std::initializer_list<std::int32_t> b) {
    return std::vector<std::int32_t>(a.begin(), a.end()) == std::vector<std::int32_t>(b);
}

int main() {
    SessionTape tape(8);
    const std::array<std::int32_t, 2> prompt{1, 2};
    const std::array<std::int32_t, 1> more{5};
    require(equals(tape.begin(prompt), {1, 2}));
    tape.complete(Completion{{3, 4}, "length", -1}, {3, 4});
    require(equals(tape.committed(), {1, 2, 3}) && tape.pending() == 4 && tape.position() == 3);
    require(equals(tape.append(more), {4, 5}));
    require(!tape.valid() && tape.position() == 3);
    rejects([&] { tape.append(more); });
    tape.complete(Completion{{6}, "context", -1}, {5, 6});
    require(equals(tape.committed(), {1, 2, 3, 4, 5}) && tape.pending() == 6);
    require(equals(tape.append(more), {6, 5}));
    tape.complete(Completion{{}, "stop", end_of_turn}, {7, -1});
    require(equals(tape.committed(), {1, 2, 3, 4, 5, 6, 5}) && tape.pending() == -1);
    rejects([&] { tape.append(more); }); // one slot cannot both append and generate
    require(tape.valid());
    tape.begin(prompt);
    tape.complete(Completion{{}, "stop", end_of_text}, {2, -1});
    require(equals(tape.append(more), {5})); // stop is not silently consumed
    tape.complete(Completion{{6}, "length", -1}, {3, 6});
    tape.forget();
    rejects([&] { tape.append(more); });
    tape.begin(prompt);
    rejects([&] { tape.complete(Completion{{3}, "length", -1}, {3, 3}); });
    require(!tape.valid());
    rejects([&] { tape.append(more); });
    tape.begin(prompt);
    tape.complete(Completion{{}, "stop", end_of_turn}, {2, -1});
    const std::array<std::int32_t, 1> invalid{-1};
    rejects([&] { tape.append(invalid); });
    require(tape.valid());
}
