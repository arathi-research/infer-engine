#include "boundary.hpp"
#include "generation.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>

// Synthetic CPU steps only. Render IDs literally; this fixture has no tokenizer or model.
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_boundary_bridge PATH BINDING\n";
        return 2;
    }
    try {
        constexpr int context = 20, limit = 3;
        constexpr std::array<std::int32_t, 10> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, infer::end_of_text};
        constexpr std::array<std::uint16_t, 8> ranks{0, 257, 2, 259, 4, 261, 6, 263};
        constexpr std::size_t per_token = 40 * ranks.size();
        std::array<std::uint16_t, 8 * per_token> routes;
        for (std::size_t i = 0; i < routes.size(); ++i) routes[i] = ranks[i % ranks.size()];

        infer::BoundaryFile trace(argv[1], argv[2]);
        trace.begin(1, context, limit, prompt.size());
        auto step = [&](std::span<const std::int32_t> inputs, std::int64_t position,
                        std::span<std::int32_t> picks) {
            for (std::size_t i = 0; i < inputs.size(); ++i)
                picks[i] = inputs[i] == infer::end_of_text ? 10 : inputs[i] + 1;
            trace.window(position, inputs, picks, std::span(routes).first(inputs.size() * per_token));
            return inputs.size();
        };
        infer::GenerationProgress progress;
        const auto result = infer::drive_generation(prompt, limit, context, step, &progress);
        trace.fence(result, progress.committed, progress.pending);
        trace.close();

        std::cout << "{\"text\":\"";
        for (auto id : result.ids) std::cout << '<' << id << '>';
        std::cout << "\",\"ids\":[";
        for (std::size_t i = 0; i < result.ids.size(); ++i)
            std::cout << (i ? "," : "") << result.ids[i];
        std::cout << "],\"prompt_tokens\":" << prompt.size() << ",\"completion_tokens\":" << result.ids.size()
                  << ",\"finish_reason\":\"" << result.finish_reason << "\",\"stop_id\":";
        if (result.stop_id < 0) std::cout << "null";
        else std::cout << result.stop_id;
        std::cout << "}\n" << std::flush;
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
