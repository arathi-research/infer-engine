#include "session_request.hpp"

#include <charconv>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace infer {
namespace {
[[noreturn]] void fail() { throw std::runtime_error("invalid session requests JSON"); }

bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

// Decode member names before comparing them, including escaped spellings.
class Reader {
public:
    explicit Reader(std::string_view text) : text_(text) {}

    std::vector<SessionRequest> read() {
        std::vector<SessionRequest> requests;
        expect('[');
        if (peek() == ']') fail();
        int total = 0;
        for (;;) {
            if (requests.size() == 32) fail();
            SessionRequest row{};
            unsigned fields = 0;
            expect('{');
            if (peek() == '}') fail();
            for (;;) {
                const std::string key = string();
                expect(':');
                unsigned bit;
                if (key == "op") {
                    bit = 1u << 0;
                    const std::string op = string();
                    if (op == "split") row.op = SessionOp::split;
                    else if (op == "save") row.op = SessionOp::save;
                    else if (op == "restore") row.op = SessionOp::restore;
                    else if (op == "reuse") row.op = SessionOp::reuse;
                    else if (op == "append") row.op = SessionOp::append;
                    else if (op == "reset") row.op = SessionOp::reset;
                    else if (op == "replay") row.op = SessionOp::replay;
                    else fail();
                } else if (key == "owner") { bit = 1u << 1; row.owner = string(); }
                else if (key == "workspace") { bit = 1u << 2; row.workspace = string(); }
                else if (key == "revision") { bit = 1u << 3; row.revision = string(); }
                else if (key == "share") { bit = 1u << 4; row.share = string(); }
                else if (key == "branch") { bit = 1u << 5; row.branch = string(); }
                else if (key == "prompt") { bit = 1u << 6; row.prompt = string(); }
                else if (key == "generation") { bit = 1u << 7; row.generation = integer(1, INT64_MAX); }
                else if (key == "cut") { bit = 1u << 8; row.cut = static_cast<int>(integer(0, 262143)); }
                else if (key == "max_tokens") { bit = 1u << 9; row.max_tokens = static_cast<int>(integer(1, 8192)); }
                else fail();
                if (fields & bit) fail();
                fields |= bit;
                if (peek() != ',') break;
                expect(',');
            }
            expect('}');
            if (fields != (1u << 10) - 1 || row.owner.size() > 128 ||
                row.workspace.size() > 128 || row.revision.size() > 128 ||
                row.share.size() > 128 || row.branch.size() > 128) fail();
            if (row.op == SessionOp::append || row.op == SessionOp::reset || row.op == SessionOp::replay) {
                if (row.cut != 0) fail();
            } else if (row.cut == 0) fail();
            if (row.op == SessionOp::append || row.op == SessionOp::replay) {
                if (requests.empty()) fail();
                const auto& prev = requests.back();
                if (row.op == SessionOp::replay && prev.op != SessionOp::reset) fail();
                if (row.owner != prev.owner || row.workspace != prev.workspace ||
                    row.revision != prev.revision || row.share != prev.share ||
                    row.generation != prev.generation || row.branch != prev.branch) fail();
            }
            total += row.max_tokens;
            if (total > 8192) fail();
            requests.push_back(std::move(row));
            if (peek() != ',') break;
            expect(',');
        }
        expect(']');
        if (peek() != '\0') fail();
        return requests;
    }

private:
    char peek() {
        while (pos_ < text_.size() && space(text_[pos_])) ++pos_;
        return pos_ == text_.size() ? '\0' : text_[pos_];
    }
    void expect(char c) {
        if (peek() != c) fail();
        ++pos_;
    }
    static unsigned hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        fail();
    }
    unsigned code_unit() {
        if (text_.size() - pos_ < 4) fail();
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) n = n * 16 + hex(text_[pos_++]);
        return n;
    }
    std::string string() {
        if (peek() != '"') fail();
        ++pos_;
        std::string result;
        while (pos_ < text_.size()) {
            unsigned char c = text_[pos_++];
            if (c == '"') {
                if (result.empty()) fail();
                return result;
            }
            if (c < 0x20) fail();
            if (c >= 0x80) {
                unsigned length;
                if (c >= 0xc2 && c <= 0xdf) length = 2;
                else if (c >= 0xe0 && c <= 0xef) length = 3;
                else if (c >= 0xf0 && c <= 0xf4) length = 4;
                else fail();
                if (text_.size() - pos_ < length - 1) fail();
                unsigned char second = static_cast<unsigned char>(text_[pos_]);
                if (second < 0x80 || second > 0xbf ||
                    (c == 0xe0 && second < 0xa0) || (c == 0xed && second > 0x9f) ||
                    (c == 0xf0 && second < 0x90) || (c == 0xf4 && second > 0x8f)) fail();
                result.push_back(static_cast<char>(c));
                for (unsigned i = 1; i < length; ++i) {
                    unsigned char continuation = static_cast<unsigned char>(text_[pos_++]);
                    if (continuation < 0x80 || continuation > 0xbf) fail();
                    result.push_back(static_cast<char>(continuation));
                }
                continue;
            }
            if (c != '\\') { result.push_back(static_cast<char>(c)); continue; }
            if (pos_ == text_.size()) fail();
            c = text_[pos_++];
            switch (c) {
            case '"': case '\\': case '/': result.push_back(static_cast<char>(c)); break;
            case 'b': result.push_back('\b'); break;
            case 'f': result.push_back('\f'); break;
            case 'n': result.push_back('\n'); break;
            case 'r': result.push_back('\r'); break;
            case 't': result.push_back('\t'); break;
            case 'u': {
                unsigned n = code_unit();
                if (n >= 0xd800 && n <= 0xdbff) {
                    if (text_.size() - pos_ < 6 || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') fail();
                    pos_ += 2;
                    unsigned low = code_unit();
                    if (low < 0xdc00 || low > 0xdfff) fail();
                    n = 0x10000 + ((n - 0xd800) << 10) + low - 0xdc00;
                } else if (n >= 0xdc00 && n <= 0xdfff) fail();
                if (n == 0) fail();
                if (n < 0x80) result.push_back(static_cast<char>(n));
                else if (n < 0x800) {
                    result.push_back(static_cast<char>(0xc0 | (n >> 6)));
                    result.push_back(static_cast<char>(0x80 | (n & 0x3f)));
                } else if (n < 0x10000) {
                    result.push_back(static_cast<char>(0xe0 | (n >> 12)));
                    result.push_back(static_cast<char>(0x80 | ((n >> 6) & 0x3f)));
                    result.push_back(static_cast<char>(0x80 | (n & 0x3f)));
                } else {
                    result.push_back(static_cast<char>(0xf0 | (n >> 18)));
                    result.push_back(static_cast<char>(0x80 | ((n >> 12) & 0x3f)));
                    result.push_back(static_cast<char>(0x80 | ((n >> 6) & 0x3f)));
                    result.push_back(static_cast<char>(0x80 | (n & 0x3f)));
                }
                break;
            }
            default: fail();
            }
        }
        fail();
    }
    std::uint64_t integer(std::uint64_t min, std::uint64_t max) {
        if (peek() < '0' || peek() > '9') fail();
        const size_t start = pos_;
        while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        if (pos_ - start > 1 && text_[start] == '0') fail();
        std::uint64_t value = 0;
        auto parsed = std::from_chars(text_.data() + start, text_.data() + pos_, value);
        if (parsed.ec != std::errc{} || value < min || value > max) fail();
        return value;
    }
    std::string_view text_;
    size_t pos_ = 0;
};
} // namespace

std::vector<SessionRequest> session_requests(std::string_view json) {
    if (json.empty() || json.size() > 8u * 1024 * 1024 || json.find('\0') != std::string_view::npos) fail();
    return Reader(json).read();
}
} // namespace infer
