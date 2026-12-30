#include "session_probe.hpp"

#include <cassert>
#include <limits>

namespace {
using namespace infer;

void rejects(auto operation) {
    try {
        operation();
    } catch (const std::runtime_error&) {
        return;
    }
    assert(false && "expected rejection");
}

void score_edges() {
    auto ties = session_probe_top(std::array{1.0f, -0.0f, 4.0f, 4.0f, 4.0f}, 2);
    assert(ties[0].id == 2 && ties[0].score == 4.0f && ties[1].id == 3 && ties[1].score == 4.0f);
    auto zeros = session_probe_top(std::array{-0.0f, 0.0f, -1.0f}, 0);
    assert(zeros[0].id == 0 && std::signbit(zeros[0].score));
    assert(zeros[1].id == 1 && !std::signbit(zeros[1].score));
    rejects([] { session_probe_top(std::array{3.0f, 4.0f}, 0); });
    rejects([] { session_probe_top(std::array{4.0f, 3.0f, std::numeric_limits<float>::quiet_NaN()}, 0); });
    rejects([] { session_probe_top(std::array{4.0f, -std::numeric_limits<float>::infinity(), 3.0f}, 0); });
}

using Routes = decltype(ProbeWindow::routes);

Routes ordered_routes(int width) {
    Routes routes{};
    for (int l = 0; l < ProbeWindow::layers; ++l)
        for (int t = 0; t < width; ++t)
            for (int r = 0; r < ProbeWindow::ranks; ++r)
                routes[(l * width + t) * ProbeWindow::ranks + r] = (l + t * 8 + r) + (t % 2 ? 256 : 0);
    return routes;
}

auto active_words(const Routes& routes, int width) {
    return std::span(routes).first(ProbeWindow::layers * width * ProbeWindow::ranks);
}

void fingerprint_edges() {
    ProbeWindow window;
    std::array<float, 2 * ProbeWindow::embedding> x{};
    x[0] = 1.0f;
    x[1] = -0.0f;
    x[ProbeWindow::embedding] = std::numeric_limits<float>::quiet_NaN();
    const auto routes = ordered_routes(2);
    const auto words = active_words(routes, 2);
    window.begin(10, 2);
    for (int l = 0; l < ProbeWindow::layers; ++l)
        window.activation(l, 2, 8, x.data());
    window.finish(words);
    assert(window.activations.front() == 0x2218c12dc4d2b898ull);
    assert(window.activations.back() == window.activations.front());
    assert(window.layer_routes(39)[7] == 46 && window.layer_routes(39)[8] == 303 &&
           window.layer_routes(39).back() == 310);
    rejects([&] { window.finish(words.first(words.size() - 1)); });

    x[1] = 0.0f;
    window.begin(10, 2);
    for (int l = 0; l < ProbeWindow::layers; ++l)
        window.activation(l, 2, 8, x.data());
    window.finish(words);
    assert(window.activations.front() == 0xb591b231447f6218ull);

    window.begin(10, 2);
    for (int l = 0; l < ProbeWindow::layers; ++l)
        if (l != 1) window.activation(l, 2, 8, x.data());
    rejects([&] { window.finish(words); });

    window.begin(10, 2);
    for (int l = 0; l < ProbeWindow::layers; ++l)
        window.activation(l, 2, 8, l == 1 ? x.data() + ProbeWindow::embedding : x.data());
    rejects([&] { window.finish(words); });
}

void cold_and_warm_coordinates() {
    SessionProbe probe;
    SessionRequest request{.op = SessionOp::save, .owner = "o", .workspace = "w", .revision = "r",
                           .share = "s", .branch = "b", .prompt = "p", .generation = 1, .cut = 10,
                           .max_tokens = 2};
    int copies = 0;
    const auto step = [&](int pos, int width, int pick) {
        auto* window = probe.watch(pos, width);
        if (!window) return;
        std::array<float, ProbeWindow::embedding> x{};
        x[0] = static_cast<float>(pos);
        for (int l = 0; l < ProbeWindow::layers; ++l)
            window->activation(l, width, 8, x.data());
        const auto routes = ordered_routes(width);
        probe.observe(active_words(routes, width), pick, [&](int row, float* scores) {
            assert(pos + width >= 21 && row == width - 1 && !generation_detail::stop_token(pick));
            ++copies;
            std::fill_n(scores, vocabulary_size, -8.0f);
            scores[pick] = 3.25f;
            scores[1] = 2.5f;
            return true;
        });
    };

    probe.begin(request, 21);
    step(0, 8, 2);
    step(8, 2, 2);
    step(10, 8, 2);
    step(18, 3, 5);
    step(21, 1, 6);
    const Completion capped{{5, 6}, "length", -1};
    rejects([&] { probe.finish(23, 0, capped); });
    probe.finish(22, 0, capped);
    assert(probe.committed() == 22 && probe.first().pos == 0 && probe.suffix().pos == 10);
    assert(probe.final().pos == 21 && probe.final().width == 1);
    assert(copies == 2 && (*probe.top())[0].id == 6 && (*probe.top())[1].score == 2.5f);
    const auto cold_suffix = probe.suffix().activations.front();

    request.op = SessionOp::reuse;
    request.max_tokens = 3;
    probe.begin(request, 21);
    step(10, 8, 2);
    step(18, 3, 5);
    step(21, 1, 6);
    step(22, 1, end_of_turn);
    probe.finish(23, 10, {{5, 6}, "stop", end_of_turn});
    assert(probe.first().pos == 10 && probe.suffix().activations.front() == cold_suffix);
    assert(probe.final().pos == 22 && probe.final().width == 1);
    assert(copies == 4 && (*probe.top())[0].id == 6);

    probe.begin(request, 21);
    step(10, 8, 2);
    step(18, 3, end_of_text);
    probe.finish(21, 10, {{}, "stop", end_of_text});
    assert(copies == 4 && !probe.top() && probe.final().width == 3);
}
} // namespace

int main() {
    score_edges();
    fingerprint_edges();
    cold_and_warm_coordinates();
}
