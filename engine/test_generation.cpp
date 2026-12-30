#include "generation.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <numeric>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infer;

void require(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("generation boundary test failed at line " + std::to_string(where.line()));
}

struct Steps {
    std::vector<std::int32_t> seen;
    std::vector<std::size_t> widths;
    std::int32_t stop_after = -1;
    std::int32_t stop_id = end_of_turn;

    std::size_t operator()(std::span<const std::int32_t> in, std::int64_t pos, std::span<std::int32_t> out) {
        require(pos == static_cast<std::int64_t>(seen.size()));
        require(in.size() == out.size() && !in.empty() && in.size() <= 8);
        widths.push_back(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            seen.push_back(in[i]);
            out[i] = in[i] == stop_after ? stop_id : (in[i] == end_of_text ? 10 : in[i] + 1);
        }
        return in.size();
    }
};

template <class F>
void rejects(F f, std::source_location where = std::source_location::current()) {
    bool threw = false;
    try { f(); } catch (const std::runtime_error&) { threw = true; }
    require(threw, where);
}

void window_boundaries() {
    const std::array<std::int32_t, 17> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<std::size_t> expected_widths[]{
        {1, 1, 1}, {7, 1, 1}, {8, 1, 1}, {8, 1, 1, 1},
        {8, 7, 1, 1}, {8, 8, 1, 1}, {8, 8, 1, 1, 1},
    };
    const int prompt_widths[]{1, 7, 8, 9, 15, 16, 17};
    for (std::size_t i = 0; i < std::size(prompt_widths); ++i) {
        const auto n = prompt_widths[i];
        Steps steps;
        GenerationProgress progress;
        const auto result = drive_generation(std::span(prompt).first(n), 3, 32, steps, &progress);
        require(steps.widths == expected_widths[i]);
        std::vector<std::int32_t> committed(n + 2);
        std::iota(committed.begin(), committed.end(), 1);
        require(steps.seen == committed);
        require(result.ids == std::vector<std::int32_t>({n + 1, n + 2, n + 3}));
        require(result.finish_reason == "length" && result.stop_id == -1);
        require(progress.committed == n + 2 && progress.pending == n + 3);
    }
}

const std::array<std::int32_t, 10> golden_prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, end_of_text};

void terminal_cursor() {
    Steps steps;
    GenerationProgress progress;
    const auto result = drive_generation(golden_prompt, 3, 20, steps, &progress);
    require(result.ids == std::vector<std::int32_t>({10, 11, 12}));
    require(result.finish_reason == "length" && result.stop_id == -1);
    require(steps.widths == std::vector<std::size_t>({8, 2, 1, 1}));
    auto expected = std::vector<std::int32_t>(golden_prompt.begin(), golden_prompt.end());
    expected.push_back(10);
    expected.push_back(11);
    require(steps.seen == expected && progress.committed == 12 && progress.pending == 12);

    require(consume_pending(progress, 20, steps) == 13);
    expected.push_back(12);
    require(steps.seen == expected && progress.committed == 13 && progress.pending == -1);
    rejects([&] { consume_pending(progress, 20, steps); });
    require(steps.seen == expected && progress.committed == 13);

    constexpr std::int32_t highest = vocabulary_size - 1;
    const std::array<std::int32_t, 2> edge_prompt{highest, 0};
    auto edges = [&](auto in, auto pos, auto out) {
        if (pos == 0) {
            require(in.size() == 2 && in[0] == highest && in[1] == 0);
            out[0] = 0;
            out[1] = highest;
        } else {
            require(pos == 2 && in.size() == 1 && in[0] == highest);
            out[0] = 0;
        }
        return in.size();
    };
    const auto edge_result = drive_generation(edge_prompt, 1, 3, edges, &progress);
    require(edge_result.ids == std::vector<std::int32_t>({highest}) && progress.pending == highest);
    require(consume_pending(progress, 3, edges) == 0 && progress.committed == 3 && progress.pending == -1);

    for (const int tokens : {2, 8}) {
        Steps cap;
        const auto capped = drive_generation(golden_prompt, tokens, 12, cap, &progress);
        require(capped.ids == std::vector<std::int32_t>({10, 11}));
        require(capped.finish_reason == (tokens == 2 ? "length" : "context") && capped.stop_id == -1);
        require(cap.seen.size() == 11 && cap.seen.back() == 10);
        require(progress.committed == 11 && progress.pending == 11);
        require(consume_pending(progress, 12, cap) == 12 && progress.committed == 12);
    }

    // Stops in intermediate prompt picks do not terminate teacher forcing.
    for (const auto stop : {end_of_text, end_of_turn}) {
        Steps immediate;
        immediate.stop_after = end_of_text;
        immediate.stop_id = stop;
        const auto stopped = drive_generation(golden_prompt, 1, 11, immediate, &progress);
        require(stopped.ids.empty() && stopped.finish_reason == "stop" && stopped.stop_id == stop);
        require(progress.committed == 10 && progress.pending == -1 && immediate.seen.size() == 10);
        rejects([&] { consume_pending(progress, 11, immediate); });

        Steps later;
        later.stop_after = 10;
        later.stop_id = stop;
        const auto after_visible = drive_generation(golden_prompt, 2, 12, later, &progress);
        require(after_visible.ids == std::vector<std::int32_t>({10}));
        require(after_visible.finish_reason == "stop" && after_visible.stop_id == stop);
        require(progress.committed == 11 && progress.pending == -1 && later.seen.back() == 10);

        Steps teacher_forced;
        teacher_forced.stop_after = 3;
        teacher_forced.stop_id = stop;
        const auto forced = drive_generation(golden_prompt, 1, 11, teacher_forced, &progress);
        require(forced.ids == std::vector<std::int32_t>({10}) && forced.finish_reason == "length");
        require(progress.committed == 10 && progress.pending == 10);
    }
}

void long_contexts() {
    struct Shape { int prompt, context, limit, visible; const char* reason; };
    for (const auto shape : {Shape{131072, 131076, 4, 4, "length"},
                             Shape{max_context - 2, max_context, 8, 2, "context"}}) {
        std::vector<std::int32_t> prompt(shape.prompt);
        for (int i = 0; i < shape.prompt; ++i) prompt[i] = i % 977 + 1;
        const auto first = prompt.back() + 1;
        std::int64_t position = 0;
        GenerationProgress progress;
        const auto result = drive_generation(prompt, shape.limit, shape.context,
            [&](auto in, auto pos, auto out) {
                require(pos == position && in.size() == out.size() && !in.empty() && in.size() <= 8);
                if (pos < shape.prompt) {
                    const auto width = static_cast<std::size_t>(std::min<std::int64_t>(8, shape.prompt - pos));
                    require(in.size() == width && std::equal(in.begin(), in.end(), prompt.begin() + pos));
                } else {
                    require(in.size() == 1 && in[0] == first + pos - shape.prompt);
                }
                std::transform(in.begin(), in.end(), out.begin(), [](auto id) { return id + 1; });
                position += static_cast<std::int64_t>(in.size());
                return in.size();
            }, &progress);
        std::vector<std::int32_t> expected(shape.visible);
        std::iota(expected.begin(), expected.end(), first);
        require(result.ids == expected && result.finish_reason == shape.reason && result.stop_id == -1);
        require(progress.committed == shape.prompt + shape.visible - 1 && position == progress.committed);
        require(progress.pending == expected.back());
    }
}

void invalid_requests_and_tails() {
    Steps steps;
    GenerationProgress previous;
    drive_generation(golden_prompt, 3, 20, steps, &previous);
    auto invalid_request = [&](auto prompt, int tokens, int context) {
        GenerationProgress progress = previous;
        rejects([&] { drive_generation(prompt, tokens, context, steps, &progress); });
        require(progress.committed == 0 && progress.pending == -1);
    };
    for (const auto context : {-1, 0, 9, 10, max_context + 1})
        invalid_request(std::span(golden_prompt), 1, context);
    for (const auto tokens : {-1, 0})
        invalid_request(std::span(golden_prompt), tokens, 20);
    invalid_request(std::span<const std::int32_t>{}, 1, 20);
    for (const auto bad : {-1, vocabulary_size}) {
        auto prompt = golden_prompt;
        prompt.back() = bad;
        invalid_request(std::span(prompt), 1, 20);
    }

    for (auto bad : {GenerationProgress{-1, 12}, GenerationProgress{0, 12},
                     GenerationProgress{20, 12}, GenerationProgress{21, 12},
                     GenerationProgress{12, -1}, GenerationProgress{12, vocabulary_size},
                     GenerationProgress{12, end_of_text}, GenerationProgress{12, end_of_turn}})
        rejects([&] { consume_pending(bad, 20, steps); });
    require(steps.seen.size() == 12);

    auto progress = previous;
    rejects([&] {
        consume_pending(progress, 20, [&](auto in, auto pos, auto out) -> std::size_t {
            steps(in, pos, out);
            throw std::runtime_error("failed after enqueue");
        });
    });
    require(steps.seen.size() == 13 && progress.committed == 0 && progress.pending == -1);
    rejects([&] { consume_pending(progress, 20, steps); });
}

void invalid_windows() {
    enum class Bad { unwritten, below_vocab, above_vocab, empty, short_width, excess_width, throws };
    for (const auto bad : {Bad::unwritten, Bad::below_vocab, Bad::above_vocab, Bad::empty,
                           Bad::short_width, Bad::excess_width, Bad::throws}) {
        // The second prompt window reuses storage from the first; row 0 is not its final pick.
        for (const auto fail_at : {0, 1, 2}) {
            if (fail_at == 2 && bad == Bad::short_width) continue;  // A decode window is a singleton.
            Steps previous;
            GenerationProgress progress;
            drive_generation(golden_prompt, 3, 20, previous, &progress);
            int windows = 0;
            rejects([&] {
                drive_generation(golden_prompt, 2, 20,
                    [&](auto in, auto, auto out) -> std::size_t {
                        const bool fail = windows++ == fail_at;
                        for (std::size_t i = 0; i < in.size(); ++i)
                            if (!fail || bad != Bad::unwritten || i != 0) out[i] = 100;
                        if (!fail) return in.size();
                        switch (bad) {
                        case Bad::unwritten: return in.size();
                        case Bad::below_vocab: out[0] = -2; return in.size();
                        case Bad::above_vocab: out[0] = vocabulary_size; return in.size();
                        case Bad::empty: return 0;
                        case Bad::short_width: return in.size() - 1;
                        case Bad::excess_width: return in.size() + 1;
                        case Bad::throws: throw std::runtime_error("enqueue failed");
                        }
                        return in.size();
                    }, &progress);
            });
            require(windows == fail_at + 1 && progress.committed == 0 && progress.pending == -1);
        }
    }
}

enum class Event { before_wait, begin, run, commit, window, final_wait, fence, none };

struct Session {
    std::vector<Event> events;
    Steps steps;
    int& publications;
    Event fail = Event::none;
    bool short_width = false;

    void record(Event event) {
        events.push_back(event);
        if (event == fail) throw std::runtime_error("failed session operation");
    }

    void wait() { record(events.empty() ? Event::before_wait : Event::final_wait); }
    void begin(int, std::size_t) { record(Event::begin); }

    std::size_t run(std::span<const std::int32_t> in, std::int64_t pos, std::span<std::int32_t> out) {
        record(Event::run);
        const auto width = steps(in, pos, out);
        record(Event::commit);
        return short_width ? width - 1 : width;
    }

    void window(std::int64_t pos, std::span<const std::int32_t> in, std::span<const std::int32_t> picks) {
        record(Event::window);
        require(std::equal(in.begin(), in.end(), steps.seen.begin() + pos));
        for (std::size_t i = 0; i < in.size(); ++i) require(picks[i] == in[i] + 1);
    }

    void fence(const Completion& result, const GenerationProgress& progress) {
        record(Event::fence);
        require(result.ids == std::vector<std::int32_t>({3, 4}) && result.finish_reason == "length");
        require(progress.committed == 3 && progress.pending == 4);
        ++publications;
    }
};

struct BatchedSession {
    std::vector<std::int32_t> seen;
    std::vector<std::size_t> widths;
    std::size_t prefix_tokens = 0;
    int resets = 0;
    bool fail_prefix = false;
    bool invalid_setup = false;
    std::int32_t stop_after = -1;
    GenerationProgress progress;
    int fences = 0;

    void wait() {}
    void begin(int, std::span<const std::int32_t>) {
        if (invalid_setup) throw std::runtime_error("invalid observer setup");
        seen.clear();
        widths.clear();
        prefix_tokens = 0;
        ++resets;
    }
    void prefix(std::span<const std::int32_t> prompt, bool batched) {
        if (fail_prefix) throw std::runtime_error("prefix failure");
        if (batched && prompt.size() > 1) {
            prefix_tokens = prompt.size() - 1;
            seen.assign(prompt.begin(), prompt.end() - 1);
        }
    }
    std::size_t run(std::span<const std::int32_t> in, std::int64_t pos, std::span<std::int32_t> out) {
        require(pos == static_cast<std::int64_t>(seen.size()));
        widths.push_back(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) {
            seen.push_back(in[i]);
            out[i] = in[i] == stop_after ? end_of_turn : in[i] + 1;
        }
        return in.size();
    }
    void window(std::int64_t, std::span<const std::int32_t>, std::span<const std::int32_t>) {}
    void fence(const Completion&, const GenerationProgress& cursor) {
        progress = cursor;
        ++fences;
    }
};

void batched_boundaries() {
    using generation_detail::run_session;
    BatchedSession session;
    bool failed = false;
    for (const int n : {1, 7, 8, 9, 2048, 2049, 2050}) {
        std::vector<std::int32_t> prompt(n, 5);
        const auto result = run_session(prompt, 3, n + 4, failed, session, true);
        require(session.prefix_tokens == static_cast<std::size_t>(n - 1));
        require(session.widths == std::vector<std::size_t>({1, 1, 1}));
        require(session.seen.size() == static_cast<std::size_t>(n + 2));
        require(result.ids == std::vector<std::int32_t>({6, 7, 8}));
        require(session.progress.committed == n + 2 && session.progress.pending == 8);
    }
    require(session.resets == 7 && session.fences == 7 && !failed);

    const std::array<std::int32_t, 2> prompt{1, 2};
    auto capped = run_session(prompt, 8, 4, failed, session, true);
    require(capped.ids == std::vector<std::int32_t>({3, 4}) && capped.finish_reason == "context");
    require(session.progress.committed == 3 && session.progress.pending == 4);
    session.stop_after = 2;
    auto stopped = run_session(prompt, 2, 4, failed, session, true);
    require(stopped.ids.empty() && stopped.finish_reason == "stop" && stopped.stop_id == end_of_turn);
    require(session.progress.committed == 2 && session.progress.pending == -1);

    for (bool setup : {false, true}) {
        BatchedSession broken;
        broken.invalid_setup = setup;
        broken.fail_prefix = !setup;
        bool latched = false;
        rejects([&] { run_session(prompt, 1, 4, latched, broken, true); });
        require(latched && broken.fences == 0 && broken.widths.empty());
        rejects([&] { run_session(prompt, 1, 4, latched, broken, true); });
        require(broken.resets == (setup ? 0 : 1));
    }
}

void publication_order() {
    using generation_detail::run_session;
    using enum Event;
    const std::array<std::int32_t, 2> prompt{1, 2};
    const std::vector<Event> success{before_wait, begin, run, commit, window, run, commit, window, final_wait, fence};
    int publications = 0;
    bool failed = false;
    Session healthy{{}, {}, publications};
    rejects([&] { run_session(prompt, 2, 2, failed, healthy); });
    require(healthy.events.empty() && !failed);
    const auto actual = run_session(prompt, 2, 4, failed, healthy);
    require(healthy.events == success && actual.ids == std::vector<std::int32_t>({3, 4}));
    require(publications == 1 && !failed);

    for (const auto error : {before_wait, begin, run, commit, window, final_wait, fence, none}) {
        failed = false;
        Session broken{{}, {}, publications, error, error == none};
        rejects([&] { run_session(prompt, 2, 4, failed, broken); });
        const auto after_failure = std::find(success.begin(), success.end(), error == none ? commit : error) + 1;
        require(broken.events == std::vector<Event>(success.begin(), after_failure));
        require(publications == 1 && failed);
        Session retry{{}, {}, publications};
        rejects([&] { run_session(prompt, 2, 4, failed, retry); });
        require(retry.events.empty() && publications == 1);
    }
}

}  // namespace

int main() {
    try {
        window_boundaries();
        terminal_cursor();
        long_contexts();
        invalid_requests_and_tails();
        invalid_windows();
        publication_order();
        batched_boundaries();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
