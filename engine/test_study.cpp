#include "study_row.hpp"

#include <iostream>
#include <string_view>

namespace {
using namespace infer;
using namespace infer::study_detail;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void rejects(F operation) {
    try { operation(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid study evidence accepted");
}

void route_rows() {
    constexpr std::size_t width = 3;
    std::array<std::uint16_t, width * route_words> window;
    for (std::size_t layer = 0; layer < route_layers; ++layer)
        for (std::size_t token = 0; token < width; ++token)
            for (std::size_t rank = 0; rank < route_ranks; ++rank)
                window[(layer * width + token) * route_ranks + rank] =
                    static_cast<std::uint16_t>(layer + 20 * token + rank + 256 * (rank % 2));

    std::string hex_row;
    append_route_row(hex_row, window, width, 2, true);
    require(hex_row.size() == 1280 && hex_row.substr(0, 32) == "280029012a002b012c002d012e002f01" &&
            hex_row.substr(32, 32) == "29002a012b002c012d002e012f003001" &&
            hex_row.substr(1248) == "4f005001510052015300540155005601",
            "prompt-end routes must use the final token of each layer and little-endian words");
    const auto first_row = hex_row;
    std::array<std::uint16_t, route_words> decode;
    for (std::size_t i = 0; i < decode.size(); ++i) decode[i] = static_cast<std::uint16_t>(0xf8 + i % 8);
    append_route_row(hex_row, decode, 1, 0, false);
    std::string expected = first_row;
    for (int i = 0; i < 40; ++i) expected += "f800f900fa00fb00fc00fd00fe00ff00";
    require(hex_row == expected, "decode row must follow prompt-end row without changing its order");

    rejects([&] { append_route_row(hex_row, std::span(window).last(window.size() - 1), width, 2, true); });
    rejects([&] { append_route_row(hex_row, window, width, width, true); });
    rejects([&] { append_route_row(hex_row, window, width, 2, false); });
    decode.back() = 0x200 | 0xff;
    rejects([&] { append_route_row(hex_row, decode, 1, 0, true); });
    decode.back() = 0x100 | 0xfe; // Same expert as rank 6, even with a different residency bit.
    rejects([&] { append_route_row(hex_row, decode, 1, 0, true); });
}

void logit_rows() {
    std::vector<float> row(vocabulary_size, -1.0f);
    row[0] = -0.0f;
    row[3] = 1.0f;
    row.back() = 1.0f;
    validate_logits(row, 3);
    rejects([&] { validate_logits(row, vocabulary_size - 1); });
    rejects([&] { validate_logits(row, -1); });
    rejects([&] { validate_logits(std::span(row).subspan(1), 2); });
    row.back() = 2.0f;
    rejects([&] { validate_logits(row, 3); });
    validate_logits(row, vocabulary_size - 1);
    row.back() = -std::numeric_limits<float>::infinity();
    rejects([&] { validate_logits(row, 3); });
    row.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { validate_logits(row, 3); });
    row.back() = 1.0f;
    const auto packed = little_endian_logits(row);
    const std::string_view bytes(reinterpret_cast<const char*>(packed.data()), packed.size());
    require(bytes.size() == 248320 * 4 && bytes.substr(0, 4) == std::string_view("\0\0\0\x80", 4) &&
            bytes.substr(4, 4) == std::string_view("\0\0\x80\xbf", 4) &&
            bytes.substr(12, 4) == std::string_view("\0\0\x80\x3f", 4) &&
            bytes.substr(bytes.size() - 4) == bytes.substr(12, 4),
            "logits payload must be raw little-endian binary32, with no row header");
}

void fences() {
    constexpr std::int64_t prompt = 262000;
    constexpr std::array<std::int32_t, 3> picks{5, 7, end_of_turn};
    const Completion stop{{5, 7}, "stop", end_of_turn};
    validate_fence(stop, picks, prompt, prompt + 2, 8, prompt + 2, -1);
    rejects([&] { validate_fence(stop, picks, prompt, prompt + 2, 8, prompt + 1, -1); });
    rejects([&] { validate_fence(stop, picks, prompt, prompt + 2, 8, prompt + 2, end_of_turn); });
    rejects([&] { validate_fence({{5, 7, end_of_turn}, "stop", end_of_turn}, picks,
                                 prompt, prompt + 2, 8, prompt + 2, -1); });
    rejects([&] { validate_fence({{5, 7}, "stop", end_of_text}, picks,
                                 prompt, prompt + 2, 8, prompt + 2, -1); });

    constexpr std::array<std::int32_t, 1> immediate_stop{end_of_text};
    validate_fence({{}, "stop", end_of_text}, immediate_stop, prompt, prompt, 8, prompt, -1);

    const auto visible = std::span(picks).first(2);
    const Completion length{{5, 7}, "length", -1};
    validate_fence(length, visible, prompt, prompt + 1, 2, prompt + 1, 7);
    rejects([&] { validate_fence(length, visible, prompt, prompt + 1, 3, prompt + 1, 7); });
    rejects([&] { validate_fence(length, visible, prompt, prompt + 1, 2, prompt + 1, 5); });
    rejects([&] { validate_fence(length, visible, prompt, prompt + 2, 2, prompt + 2, 7); });
}
}  // namespace

int main() {
    try {
        route_rows();
        logit_rows();
        fences();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
