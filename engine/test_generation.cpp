#include "generation.hpp"

#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace infer;
void require(bool ok) { if (!ok) throw std::runtime_error("generation boundary test failed"); }
struct Steps {
    std::vector<std::int32_t> seen;
    std::vector<std::size_t> widths;
    std::int32_t stop_after = -1;
    void operator()(std::span<const std::int32_t> in, std::int64_t pos, std::span<std::int32_t> out) {
        require(pos == static_cast<std::int64_t>(seen.size()));
        require(in.size() == out.size() && !in.empty() && in.size() <= 8);
        widths.push_back(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            seen.push_back(in[i]);
            out[i] = in[i] == stop_after ? end_of_turn : (in[i] == end_of_text ? 10 : in[i] + 1);
        }
    }
};
template <class F> void rejects(F f) {
    bool threw = false;
    try { f(); } catch (const std::runtime_error&) { threw = true; }
    require(threw);
}
}
int main() {
    try {
        std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, end_of_text};
        Steps s;
        auto a = drive_generation(prompt, 3, 20, s);
        require(a.ids == std::vector<std::int32_t>({10, 11, 12}));
        require(a.finish_reason == "length" && a.stop_id == -1);
        require(s.widths == std::vector<std::size_t>({8, 2, 1, 1}));
        auto expected = prompt; expected.push_back(10); expected.push_back(11);
        require(s.seen == expected);
        Steps b; b.stop_after = 10;
        auto stopped = drive_generation(prompt, 5, 20, b);
        require(stopped.ids == std::vector<std::int32_t>({10}));
        require(stopped.finish_reason == "stop" && stopped.stop_id == end_of_turn);
        require(b.seen.size() == prompt.size() + 1);
        Steps c;
        auto capped = drive_generation(prompt, 8, 12, c);
        require(capped.ids == std::vector<std::int32_t>({10, 11}));
        require(capped.finish_reason == "context" && c.seen.size() == 11);
        Steps d;
        auto exact = drive_generation(prompt, 2, 12, d);
        require(exact.finish_reason == "length" && d.seen.size() == 11);
        Steps e; e.stop_after = end_of_text;
        auto first_stop = drive_generation(prompt, 1, 11, e);
        require(first_stop.ids.empty() && first_stop.stop_id == end_of_turn && e.seen.size() == 10);
        Steps f;
        rejects([&] { drive_generation(prompt, 1, 10, f); });
        rejects([&] { drive_generation(prompt, 0, 20, f); });
        rejects([&] { drive_generation(std::span<const std::int32_t>{}, 1, 20, f); });
        std::vector<std::int32_t> bad{vocabulary_size};
        rejects([&] { drive_generation(bad, 1, 20, f); });
        require(f.seen.empty());
        rejects([&] { drive_generation(std::span<const std::int32_t>(prompt), 1, 20,
            [](auto, auto, auto out) { out.back() = vocabulary_size; }); });
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
