#include "tokenizer.hpp"

#include "config.hpp"

#include <json-c/json.h>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace infer {
namespace {

using Id = std::int32_t;
using Path = std::filesystem::path;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
using Pattern = std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>;
using Match = std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;

constexpr int merge_count = 247587;
constexpr auto no_neighbor = std::string_view::npos;
constexpr std::string_view qwen_pattern =
    R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

std::string pcre_pattern() {
    // Python regex uses Unicode White_Space. PCRE2's UCP \s can also
    // include U+180E through \h, so spell the whitespace set explicitly.
    constexpr std::string_view space = R"(\p{Z}\x{9}-\x{D}\x{85})";
    std::string program(qwen_pattern);
    program.replace(program.find(R"([^\s)") + 2, 2, space);
    for (const char kind : {'s', 'S'}) {
        const char escaped[] = {'\\', kind};
        const std::string_view escape(escaped, 2);
        std::string cls = kind == 's' ? "[" : "[^";
        cls.append(space).push_back(']');
        for (std::size_t pos = 0; (pos = program.find(escape, pos)) != std::string::npos; pos += cls.size())
            program.replace(pos, 2, cls);
    }
    return program;
}

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("tokenizer: " + message);
}

std::string read_file(const Path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size < 0 || size >= std::numeric_limits<int>::max())
        fail("cannot read " + path.string());
    std::string text(static_cast<std::size_t>(size), '\0');
    if (!input.seekg(0) || !input.read(text.data(), static_cast<std::streamsize>(text.size())))
        fail("cannot read " + path.string());
    return text;
}

Json read_json(const Path& path) {
    const auto text = read_file(path);
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(json_tokener_new(), json_tokener_free);
    if (!parser) fail("cannot allocate JSON parser");
    json_tokener_set_flags(parser.get(), JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    Json obj(json_tokener_parse_ex(parser.get(), text.data(), static_cast<int>(text.size() + 1)), json_object_put);
    if (!obj || json_tokener_get_error(parser.get()) != json_tokener_success ||
        json_tokener_get_parse_end(parser.get()) != text.size())
        fail("invalid JSON in " + path.string());
    return obj;
}

json_object* field(json_object* obj, const char* key, json_type type) {
    json_object* val = nullptr;
    if (!json_object_object_get_ex(obj, key, &val) || !json_object_is_type(val, type))
        fail(std::string("missing or invalid field ") + key);
    return val;
}

std::string_view string_value(json_object* val) {
    return {json_object_get_string(val), static_cast<std::size_t>(json_object_get_string_len(val))};
}

void validate_metadata(const Path& path) {
    const auto config = read_json(path);
    auto* cfg = config.get();
    auto* special = field(cfg, "special_ids", json_type_object);
    if (string_value(field(cfg, "model", json_type_string)) != "gpt2" ||
        string_value(field(cfg, "pre", json_type_string)) != "qwen4" ||
        string_value(field(cfg, "pre_pattern", json_type_string)) != qwen_pattern ||
        json_object_get_int64(field(cfg, "vocab_size", json_type_int)) != vocabulary_size ||
        json_object_get_int64(field(cfg, "n_merges", json_type_int)) != merge_count ||
        json_object_get_int64(field(special, "tokenizer.ggml.eos_token_id", json_type_int)) != end_of_turn ||
        json_object_get_int64(field(special, "tokenizer.ggml.padding_token_id", json_type_int)) != end_of_text ||
        json_object_get_boolean(field(cfg, "add_bos_token", json_type_boolean)) ||
        !json_object_get_boolean(field(cfg, "ignore_merges", json_type_boolean)) ||
        json_object_object_get_ex(cfg, "normalizer", nullptr))
        fail("expected the Qwen4 GPT-2 BPE pack metadata");
}

void validate_chat_template(const Path& path) {
    // These are the pack's text-only, one-user, reasoning_effort=off branches.
    // Other Jinja modes (tools, history, media) are not supported by this engine.
    const auto text = read_file(path);
    std::size_t offset = 0;
    for (const std::string_view fragment : {
             R"({{- content -}})",
             R"({%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%})",
             R"({{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}})",
             R"({{- '<|im_end|>\n' -}})",
             R"({{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}})",
             R"({%- if add_generation_prompt -%})",
             R"({{- '<|im_start|>assistant\n' -}})",
             R"({{- '<think>' -}})",
             R"({%- if effort == 'off' -%})",
             R"({{- '</think>' -}})"}) {
        const auto found = text.find(fragment, offset);
        if (found == std::string::npos) fail("unsupported Qwen4 chat template");
        offset = found + fragment.size();
    }
}

constexpr auto byte_alphabet = [] {
    std::array<int, 324> inverse{};
    inverse.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
        inverse[direct ? b : extra++] = b;
    }
    return inverse;
}();

void append_unmapped(std::string& output, std::string_view symbol) {
    for (std::size_t i = 0; i < symbol.size();) {
        const auto first = static_cast<unsigned char>(symbol[i++]);
        unsigned cp = first;
        if (first >= 0x80) {
            if (first < 0xc2 || first > 0xc5 || i == symbol.size()) fail("invalid GPT-2 byte symbol");
            const auto next = static_cast<unsigned char>(symbol[i++]);
            if ((next & 0xc0) != 0x80) fail("invalid GPT-2 byte symbol");
            cp = ((first & 0x1f) << 6) | (next & 0x3f);
        }
        if (cp >= byte_alphabet.size() || byte_alphabet[cp] < 0) fail("invalid GPT-2 byte symbol");
        output.push_back(static_cast<char>(byte_alphabet[cp]));
    }
}

std::uint64_t pair_key(Id left, Id right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

bool is_special(int type) { return type == 3 || type == 4; }

std::string replace_invalid_utf8(std::string bytes) {
    std::string repaired;
    std::size_t copied = 0;
    for (std::size_t pos = 0; pos < bytes.size();) {
        const auto begin = pos;
        const auto lead = static_cast<unsigned char>(bytes[pos++]);
        if (lead < 0x80) continue;
        const std::size_t extra = lead < 0xc2 ? 0 : lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : lead <= 0xf4 ? 3 : 0;
        while (pos < bytes.size() && pos - begin <= extra) {
            const auto b = static_cast<unsigned char>(bytes[pos]);
            if (b < 0x80 || b > 0xbf) break;
            if (pos == begin + 1 && ((lead == 0xe0 && b < 0xa0) || (lead == 0xed && b > 0x9f) ||
                                    (lead == 0xf0 && b < 0x90) || (lead == 0xf4 && b > 0x8f))) break;
            ++pos;
        }
        if (extra && pos - begin == extra + 1) continue;
        if (!copied) repaired.reserve(bytes.size());
        repaired.append(bytes, copied, begin - copied);
        repaired.append("\xef\xbf\xbd");
        copied = pos;
    }
    if (!copied) return bytes;
    repaired.append(bytes, copied, bytes.size() - copied);
    return repaired;
}

}  // namespace

struct Tokenizer::Impl {
    struct Merge { Id joined; int rank; };
    struct Node { Id id; std::size_t prev, next; };
    struct Candidate {
        int rank;
        std::size_t pos;
        Id left, right, joined;
        bool operator>(const Candidate& other) const {
            return rank > other.rank || (rank == other.rank && pos > other.pos);
        }
    };

    std::vector<std::string> tokens;
    // The byte alphabet is bijective, so lookups on unmapped bytes are equivalent
    // to looking up the byte-mapped piece. The strings backing these views never move.
    std::unordered_map<std::string_view, Id> ordinary;
    std::unordered_map<std::uint64_t, Merge> ranks;
    std::array<Id, 256> byte_ids{};
    std::size_t max_piece_bytes = 0;
    Pattern pattern{nullptr, pcre2_code_free};
    std::vector<Id> chat_prefix;
    std::vector<Id> chat_suffix;

    explicit Impl(const Path& dir) {
        validate_metadata(dir / "tokenizer.json");
        validate_chat_template(dir / "chat_template.jinja");
        const auto program = pcre_pattern();
        int error = 0;
        PCRE2_SIZE offset = 0;
        pattern.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(program.data()), program.size(),
                                    PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr));
        if (!pattern) fail("cannot compile Qwen4 pre-tokenizer (PCRE2 error " + std::to_string(error) + ")");

        const auto markers = load_vocabulary(dir);
        load_merges(dir / "merges.txt");
        const auto [start, think, end_think] = markers;
        const auto match = new_match();
        chat_prefix.push_back(start);
        encode_plain("system\nReasoning effort is set to off.", match.get(), chat_prefix);
        chat_prefix.insert(chat_prefix.end(), {end_of_turn, byte_ids['\n'], start});
        chat_suffix = {end_of_turn, byte_ids['\n'], start};
        encode_plain("assistant\n", match.get(), chat_suffix);
        chat_suffix.insert(chat_suffix.end(), {think, end_think});
    }

    std::array<Id, 3> load_vocabulary(const Path& dir) {
        const auto vocab = read_json(dir / "vocab.json");
        const auto types = read_json(dir / "token_type.json");
        if (!json_object_is_type(vocab.get(), json_type_object) ||
            json_object_object_length(vocab.get()) != vocabulary_size ||
            !json_object_is_type(types.get(), json_type_array) ||
            json_object_array_length(types.get()) != vocabulary_size)
            fail("wrong Qwen4 vocabulary or token type count");

        tokens.resize(vocabulary_size);
        ordinary.reserve(vocabulary_size);
        json_object_object_foreach(vocab.get(), key, value) {
            const auto id = json_object_get_int64(value);
            if (!json_object_is_type(value, json_type_int) || id < 0 || id >= vocabulary_size ||
                *key == '\0' || !tokens[id].empty())
                fail("invalid Qwen4 vocabulary entry");
            auto* type_entry = json_object_array_get_idx(types.get(), id);
            const auto type = json_object_get_int64(type_entry);
            if (!json_object_is_type(type_entry, json_type_int) || (type != 1 && type != 3 && type != 4 && type != 5))
                fail("invalid Qwen4 token type");
            auto& token = tokens[id];
            if (is_special(static_cast<int>(type))) token = key;
            else append_unmapped(token, key);
            if (type == 1) {
                if (!ordinary.emplace(token, static_cast<Id>(id)).second)
                    fail("duplicate ordinary Qwen4 token");
                max_piece_bytes = std::max(max_piece_bytes, token.size());
            }
        }
        for (std::size_t b = 0; b < byte_ids.size(); ++b) {
            const auto byte = static_cast<char>(b);
            const auto it = ordinary.find(std::string_view(&byte, 1));
            if (it == ordinary.end()) fail("Qwen4 vocabulary is missing a byte token");
            byte_ids[b] = it->second;
        }
        const auto marker = [&](const char* literal) {
            const auto id = json_object_get_int(field(vocab.get(), literal, json_type_int));
            if (!is_special(json_object_get_int(json_object_array_get_idx(types.get(), id))))
                fail(std::string("expected Qwen4 special token ") + literal);
            return id;
        };
        if (marker("<|im_end|>") != end_of_turn || marker("<|endoftext|>") != end_of_text)
            fail("wrong Qwen4 stop tokens");
        return {marker("<|im_start|>"), marker("<think>"), marker("</think>")};
    }

    void load_merges(const Path& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) fail("cannot read " + path.string());
        ranks.reserve(merge_count);
        std::string line, joined;
        int rank = 0;
        for (; std::getline(input, line); ++rank) {
            const auto split = line.find(' ');
            if (rank == merge_count || split == 0 || split == std::string::npos || split + 1 == line.size())
                fail("invalid Qwen4 merge at rank " + std::to_string(rank));
            joined.clear();
            const std::string_view entry(line);
            append_unmapped(joined, entry.substr(0, split));
            const auto boundary = joined.size();
            append_unmapped(joined, entry.substr(split + 1));
            const std::string_view bytes(joined);
            const auto left = ordinary.find(bytes.substr(0, boundary));
            const auto right = ordinary.find(bytes.substr(boundary));
            const auto result = ordinary.find(bytes);
            if (left == ordinary.end() || right == ordinary.end() || result == ordinary.end() ||
                !ranks.emplace(pair_key(left->second, right->second), Merge{result->second, rank}).second)
                fail("invalid Qwen4 merge at rank " + std::to_string(rank));
        }
        if (!input.eof() || input.bad() || rank != merge_count) fail("wrong Qwen4 merge count");
    }

    Match new_match() const {
        Match match(pcre2_match_data_create_from_pattern(pattern.get(), nullptr), pcre2_match_data_free);
        if (!match) fail("cannot allocate pre-tokenizer match data");
        return match;
    }

    void encode_plain(std::string_view text, pcre2_match_data* match, std::vector<Id>& out) const {
        std::uint32_t flags = PCRE2_ANCHORED;
        for (std::size_t pos = 0; pos < text.size();) {
            const int rc = pcre2_match(pattern.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(),
                                       pos, flags, match, nullptr);
            if (rc < 0) fail("cannot split input as UTF-8 (PCRE2 error " + std::to_string(rc) + ")");
            const auto end = pcre2_get_ovector_pointer(match)[1];
            if (end <= pos) fail("empty pre-tokenizer match");
            encode_piece(text.substr(pos, end - pos), out);
            pos = end;
            // PCRE2 validates the whole subject on the first match; revalidating
            // the tail at each match would make ordinary long prompts quadratic.
            flags |= PCRE2_NO_UTF_CHECK;
        }
    }

    void encode_piece(std::string_view piece, std::vector<Id>& out) const {
        if (piece.size() <= max_piece_bytes) {
            if (const auto it = ordinary.find(piece); it != ordinary.end()) {
                out.push_back(it->second);
                return;
            }
        }

        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        for (const unsigned char byte : piece) {
            const auto i = nodes.size();
            nodes.push_back({byte_ids[byte], i ? i - 1 : no_neighbor, i + 1 == piece.size() ? no_neighbor : i + 1});
        }
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
        const auto enqueue = [&](std::size_t i) {
            if (i == no_neighbor || nodes[i].next == no_neighbor) return;
            const auto left = nodes[i].id;
            const auto right = nodes[nodes[i].next].id;
            const auto found = ranks.find(pair_key(left, right));
            if (found != ranks.end()) queue.push({found->second.rank, i, left, right, found->second.joined});
        };
        for (std::size_t i = 0; i + 1 < nodes.size(); ++i) enqueue(i);
        while (!queue.empty()) {
            const auto candidate = queue.top();
            queue.pop();
            auto& left = nodes[candidate.pos];
            if (left.id != candidate.left || left.next == no_neighbor) continue;
            auto& right = nodes[left.next];
            if (right.id != candidate.right) continue;
            left.id = candidate.joined;
            left.next = right.next;
            if (left.next != no_neighbor) nodes[left.next].prev = candidate.pos;
            right.id = -1;
            enqueue(left.prev);
            enqueue(candidate.pos);
        }
        for (auto i = std::size_t{0}; i != no_neighbor; i = nodes[i].next) out.push_back(nodes[i].id);
    }
};

Tokenizer::Tokenizer(const std::string& pack) : impl_(std::make_unique<Impl>(Path(pack) / "tokenizer")) {}
Tokenizer::~Tokenizer() = default;

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool raw) const {
    const auto match = impl_->new_match();
    std::vector<Id> ids;
    if (raw) {
        impl_->encode_plain(text, match.get(), ids);
    } else {
        ids = impl_->chat_prefix;
        // Include the role's newline in the same piece stream as the payload:
        // the pre-tokenizer can group it with leading whitespace in the data.
        std::string user = "user\n";
        user.reserve(user.size() + text.size());
        user.append(text);
        impl_->encode_plain(user, match.get(), ids);
        ids.insert(ids.end(), impl_->chat_suffix.begin(), impl_->chat_suffix.end());
    }
    return ids;
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
    std::size_t size = 0;
    for (const auto id : ids) {
        if (id < 0 || id >= vocabulary_size) fail("token ID outside Qwen4 vocabulary");
        size += impl_->tokens[id].size();
    }
    std::string bytes;
    bytes.reserve(size);
    for (const auto id : ids) bytes.append(impl_->tokens[id]);
    // A code point can cross arbitrary token boundaries. Repair only after
    // assembling all bytes; in particular a partial final character becomes U+FFFD.
    return replace_invalid_utf8(std::move(bytes));
}

}  // namespace infer
