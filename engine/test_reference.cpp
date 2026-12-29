#include "reference.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using infer::Completion;
using infer::end_of_text;
using infer::end_of_turn;
using infer::reference_detail::Control;

void require(bool ok, const char* message) {
    if (!ok) throw std::logic_error(message);
}

template<class Call>
void rejects(Call call) {
    try { call(); }
    catch (const std::runtime_error&) { return; }
    throw std::logic_error("reference accepted invalid input or backend failure");
}

enum Event { wait, reset, begin, start, run, callbacks, finite, head, commit, routes, window, fence };
constexpr auto window_order = std::array{start, run, callbacks, finite, head, commit, routes, window};

std::vector<Event> order(std::size_t windows) {
    std::vector<Event> events{wait, reset, begin};
    for (std::size_t i = 0; i < windows; ++i)
        events.insert(events.end(), window_order.begin(), window_order.end());
    events.insert(events.end(), {wait, fence});
    return events;
}

struct Window {
    std::int64_t position;
    std::vector<std::int32_t> inputs, picks;
};

enum class Bad { none, partial, missing, range, nonfinite };

struct Fixture final : infer::BoundarySink {
    std::vector<Window> script;
    std::vector<Event> events;
    std::uint64_t generation = 1;
    int context = 20;
    std::size_t fail_at = 0;
    Bad bad = Bad::none;
    Completion receipt;
    std::int64_t committed = -1;
    std::int32_t pending = -2;

    explicit Fixture(std::vector<Window> windows) : script(std::move(windows)) {
        for (std::size_t i = 0; i < route_words_.size(); ++i)
            route_words_[i] = static_cast<std::uint16_t>(i % 8 + (i % 2 ? 256 : 0));
    }

    Completion generate(Control& control, std::span<const std::int32_t> prompt, int cap) {
        prompt_size_ = prompt.size();
        cap_ = cap;
        return control.generate(prompt, cap, *this, *this);
    }

    void wait_commit() { record(wait); }
    void reset() {
        record(Event::reset);
        used_ = 0;
    }
    void begin(std::uint64_t gen, int ctx, int cap, std::size_t size) override {
        record(Event::begin);
        require(gen == generation && ctx == context && cap == cap_ && size == prompt_size_,
                "incorrect request start");
    }
    void start_routes() { record(start); }
    std::size_t run(std::span<const std::int32_t> inputs, std::int64_t pos, std::span<std::int32_t> picks) {
        record(Event::run);
        const auto& expected = script.at(used_++);
        require(pos == expected.position && std::ranges::equal(inputs, expected.inputs) &&
                picks.size() == expected.picks.size(), "incorrect input window or position");
        const auto assigned = expected.picks.size() - fault(Bad::missing);
        std::copy_n(expected.picks.begin(), assigned, picks.begin());
        if (fault(Bad::range)) picks.back() = infer::vocabulary_size;
        return picks.size() - fault(Bad::partial);
    }
    void check_callbacks() { record(callbacks); }
    int nonfinite_row() {
        record(finite);
        return fault(Bad::nonfinite) ? 0 : -1;
    }
    void capture_head(std::uint64_t gen, std::int64_t pos, std::span<const std::int32_t> picks) {
        record(head);
        require(gen == generation && pos == current().position && std::ranges::equal(picks, current().picks),
                "head capture did not see the actual picks");
    }
    void commit(std::size_t width) {
        record(Event::commit);
        require(width == current().inputs.size(), "partial reference commit");
    }
    std::span<const std::uint16_t> finish_routes() {
        record(routes);
        return current_routes();
    }
    void window(std::int64_t pos, std::span<const std::int32_t> inputs,
                std::span<const std::int32_t> picks, std::span<const std::uint16_t> route) override {
        record(Event::window);
        require(pos == current().position && std::ranges::equal(inputs, current().inputs) &&
                std::ranges::equal(picks, current().picks) && std::ranges::equal(route, current_routes()),
                "trace did not receive the actual window and routes");
    }
    void fence(const Completion& result, std::int64_t at, std::int32_t next) override {
        record(Event::fence);
        require(used_ == script.size(), "fenced before all scripted windows were used");
        receipt = result;
        committed = at;
        pending = next;
    }

private:
    std::size_t used_ = 0, prompt_size_ = 0;
    int cap_ = 0;
    std::array<std::uint16_t, 8 * 40 * 8> route_words_;

    bool fault(Bad kind) const { return used_ == 2 && bad == kind; }
    const Window& current() const { return script.at(used_ - 1); }
    std::span<const std::uint16_t> current_routes() const {
        return std::span(route_words_).first(current().inputs.size() * 40 * 8);
    }
    void record(Event event) {
        events.push_back(event);
        if (events.size() == fail_at) throw std::runtime_error("scripted backend or observer failure");
    }
};

void terminal(const Fixture& f, const Completion& result, std::initializer_list<std::int32_t> ids,
              std::string_view reason, int stop, std::int64_t committed, std::int32_t pending) {
    require(std::ranges::equal(result.ids, ids) && result.finish_reason == reason && result.stop_id == stop,
            "incorrect visible completion");
    require(f.receipt.ids == result.ids && f.receipt.finish_reason == reason && f.receipt.stop_id == stop &&
            f.committed == committed && f.pending == pending, "incorrect published fence");
    require(f.events == order(f.script.size()), "incorrect reset, window, or fence ordering");
}

void fresh_and_dirty() {
    constexpr std::array<std::int32_t, 10> a{1, 2, 3, 4, 5, 6, 7, 8, 9, end_of_text};
    constexpr std::array<std::int32_t, 1> b{33};
    const std::vector<Window> arithmetic{
        {0, {1, 2, 3, 4, 5, 6, 7, 8}, {2, 3, 4, 5, 6, 7, 8, end_of_turn}},
        {8, {9, end_of_text}, {end_of_text, 10}},
        {10, {10}, {11}}, {11, {11}, {12}},
    };
    Control control(20);
    Fixture f(arithmetic);
    terminal(f, f.generate(control, a, 3), {10, 11, 12}, "length", -1, 12, 12);
    f.events.clear();
    f.script = {{0, {33}, {end_of_turn}}};
    f.generation = 2;
    terminal(f, f.generate(control, b, 5), {}, "stop", end_of_turn, 1, -1);
    f.events.clear();
    f.script = arithmetic;
    f.generation = 3;
    terminal(f, f.generate(control, a, 3), {10, 11, 12}, "length", -1, 12, 12);
    f.events.clear();
    f.script.resize(2);
    f.generation = 4;
    terminal(f, f.generate(control, a, 1), {10}, "length", -1, 10, 10);
}

void termination() {
    constexpr std::array<std::int32_t, 2> prompt{1, 2};
    Control control(4);
    Fixture f({{0, {1, 2}, {2, 3}}, {2, {3}, {end_of_text}}});
    f.context = 4;
    terminal(f, f.generate(control, prompt, 2), {3}, "stop", end_of_text, 3, -1);
    f.events.clear();
    ++f.generation;
    f.script[1].picks = {4};
    terminal(f, f.generate(control, prompt, 2), {3, 4}, "length", -1, 3, 4);
    f.events.clear();
    ++f.generation;
    terminal(f, f.generate(control, prompt, 3), {3, 4}, "context", -1, 3, 4);
    f.events.clear();
    ++f.generation;
    f.script = {{0, {1, 2}, {3, end_of_text}}};
    terminal(f, f.generate(control, prompt, 1), {}, "stop", end_of_text, 2, -1);
}

void invalid_request() {
    constexpr std::array<std::int32_t, 1> prompt{1}, negative{-1}, too_high{infer::vocabulary_size};
    constexpr std::array<std::int32_t, 2> full{1, 2};
    Control control(2);
    Fixture f({{0, {1}, {2}}});
    f.context = 2;
    rejects([&] { f.generate(control, {}, 1); });
    rejects([&] { f.generate(control, prompt, 0); });
    rejects([&] { f.generate(control, full, 1); });
    rejects([&] { f.generate(control, negative, 1); });
    rejects([&] { f.generate(control, too_high, 1); });
    require(f.events.empty(), "invalid request touched backend state");
    terminal(f, f.generate(control, prompt, 1), {2}, "length", -1, 1, 2);
}

void phase_failures() {
    constexpr std::array<std::int32_t, 1> prompt{1};
    const auto normal = order(1);
    for (std::size_t phase = 1; phase <= normal.size(); ++phase) {
        Control control(20);
        Fixture f({{0, {1}, {2}}});
        f.fail_at = phase;
        rejects([&] { f.generate(control, prompt, 1); });
        const auto expected = std::span(normal).first(phase);
        require(std::ranges::equal(f.events, expected) && f.committed == -1,
                "failed backend or observer step published or advanced evidence");
        f.fail_at = 0;
        rejects([&] { f.generate(control, prompt, 1); });
        require(std::ranges::equal(f.events, expected), "failed session was reused");
    }
}

void corrupt_windows() {
    constexpr std::array<std::int32_t, 10> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (Bad bad : {Bad::partial, Bad::missing, Bad::range, Bad::nonfinite}) {
        Control control(20);
        Fixture f({{0, {1, 2, 3, 4, 5, 6, 7, 8}, {2, 3, 4, 5, 6, 7, 8, 9}},
                   {8, {9, 10}, {10, 11}}});
        f.bad = bad;
        rejects([&] { f.generate(control, prompt, 1); });
        const auto normal = order(2);
        const auto expected = std::span(normal).first(3 + window_order.size() + (bad == Bad::partial ? 2 : 4));
        require(std::ranges::equal(f.events, expected), "corrupt window was observed, committed or fenced");
        f.bad = Bad::none;
        rejects([&] { f.generate(control, prompt, 1); });
        require(std::ranges::equal(f.events, expected), "corrupt session was reused");
    }
}
}  // namespace

int main() {
    try {
        fresh_and_dirty();
        termination();
        invalid_request();
        phase_failures();
        corrupt_windows();
    } catch (const std::exception& e) {
        std::cerr << "test_reference: " << e.what() << '\n';
        return 1;
    }
}
