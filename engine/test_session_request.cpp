#include "session_request.hpp"

#include <stdexcept>
#include <string>

using namespace infer;

void require(bool ok) { if (!ok) throw std::runtime_error("session request test failed"); }
template<class F> void rejects(F f) {
    bool caught = false;
    try { f(); } catch (const std::runtime_error&) { caught = true; }
    require(caught);
}

std::string row(const std::string& op = "split", const std::string& cut = "1",
                const std::string& branch = "b", const std::string& limit = "1") {
    return "{\"op\":\"" + op + "\",\"owner\":\"o\",\"workspace\":\"w\","
           "\"revision\":\"r\",\"share\":\"s\",\"branch\":\"" + branch +
           "\",\"prompt\":\"hello\",\"generation\":1,\"cut\":" + cut +
           ",\"max_tokens\":" + limit + "}";
}
std::string batch(const std::string& rows) { return "[" + rows + "]"; }
void replace_once(std::string& s, const std::string& from, const std::string& to) {
    auto p = s.find(from);
    require(p != std::string::npos);
    s.replace(p, from.size(), to);
}

int main() {
    auto requests = session_requests(" \n" + batch(row() + "," + row("append", "0") + "," +
                                                   row("reset", "0")) + " \t");
    require(requests.size() == 3 && requests[0].op == SessionOp::split &&
            requests[1].op == SessionOp::append && requests[2].op == SessionOp::reset &&
            requests[0].generation == 1 && requests[0].prompt == "hello");
    for (const char* op : {"save", "restore", "reuse"})
        require(session_requests(batch(row(op)))[0].cut == 1);
    require(session_requests(batch(row("split", "262143", "b", "8192")))[0].max_tokens == 8192);
    auto generation = row();
    replace_once(generation, "\"generation\":1", "\"generation\":9223372036854775807");
    require(session_requests(batch(generation))[0].generation == 9223372036854775807ULL);
    for (const char* value : {"0", "00", "01", "0001", "-1", "+1", "9223372036854775808", "18446744073709551616", "1.0", "1e0", "true", "\"1\""}) {
        auto bad = row();
        replace_once(bad, "\"generation\":1", std::string("\"generation\":") + value);
        rejects([&] { session_requests(batch(bad)); });
    }
    for (const char* cut : {"0", "00", "01", "262144", "-1", "1.0"})
        rejects([&] { session_requests(batch(row("split", cut))); });
    for (const char* limit : {"0", "00", "01", "8193", "-1", "true"})
        rejects([&] { session_requests(batch(row("split", "1", "b", limit))); });
    rejects([&] { session_requests(batch(row("append", "0"))); });
    rejects([&] { session_requests(batch(row() + "," + row("append", "0", "other"))); });
    for (const char* field : {"owner", "workspace", "revision", "share", "generation"}) {
        auto second = row("append", "0");
        std::string key = std::string("\"") + field + "\":";
        auto pos = second.find(key) + key.size();
        if (std::string(field) == "generation") second.replace(pos, 1, "2");
        else second.insert(pos + 1, "x");
        rejects([&] { session_requests(batch(row() + "," + second)); });
    }
    require(session_requests(batch(row("reset", "0") + "," + row("replay", "0")))[1].op == SessionOp::replay);
    rejects([&] { session_requests(batch(row("replay", "0"))); });
    rejects([&] { session_requests(batch(row("reset", "0") + "," + row("replay", "1"))); });
    for (const char* op : {"split", "save", "restore", "reuse"})
        rejects([&] { session_requests(batch(row(op) + "," + row("replay", "0"))); });
    for (const char* op : {"append", "replay"})
        rejects([&] { session_requests(batch(row("reset", "0") + "," + row(op, "0") + "," + row("replay", "0"))); });
    rejects([&] { session_requests(batch(row("reset", "0") + "," + row("replay", "0", "other"))); });
    for (const char* field : {"owner", "workspace", "revision", "share", "generation"}) {
        auto second = row("replay", "0");
        std::string key = std::string("\"") + field + "\":";
        auto pos = second.find(key) + key.size();
        if (std::string(field) == "generation") second.replace(pos, 1, "2");
        else second.insert(pos + 1, "x");
        rejects([&] { session_requests(batch(row("reset", "0") + "," + second)); });
    }
    rejects([&] { session_requests(batch(row("append", "1"))); });
    rejects([&] { session_requests(batch(row("reset", "1"))); });
    rejects([&] { session_requests(batch(row("unknown"))); });
    rejects([&] { session_requests(batch(row() + "," + row("reset", "0", "b", "8192"))); });
    auto duplicate = row();
    replace_once(duplicate, "\"owner\":\"o\"", "\"owner\":\"o\",\"ow\\u006eer\":\"x\"");
    rejects([&] { session_requests(batch(duplicate)); });
    auto extra = row();
    replace_once(extra, "\"owner\":\"o\"", "\"owner\":\"o\",\"other\":1");
    rejects([&] { session_requests(batch(extra)); });
    auto missing = row();
    replace_once(missing, "\"owner\":\"o\",", "");
    rejects([&] { session_requests(batch(missing)); });
    for (const char* value : {"", "\\u0000", "\\ud800", "\\udc00"}) {
        auto bad = row();
        replace_once(bad, "\"hello\"", std::string("\"") + value + "\"");
        rejects([&] { session_requests(batch(bad)); });
    }
    auto unicode = row();
    replace_once(unicode, "hello", "\\ud83d\\ude00");
    require(session_requests(batch(unicode))[0].prompt == "\xf0\x9f\x98\x80");
    auto raw_control = row();
    replace_once(raw_control, "hello", std::string("a\nb"));
    rejects([&] { session_requests(batch(raw_control)); });
    auto escapes = row();
    replace_once(escapes, "hello", "\\\"\\\\\\/\\b\\f\\n\\r\\t\\u00e9");
    require(session_requests(batch(escapes))[0].prompt == "\"\\/\b\f\n\r\t\xc3\xa9");
    auto bad_pair = row();
    replace_once(bad_pair, "hello", "\\ud800\\u0041");
    rejects([&] { session_requests(batch(bad_pair)); });
    auto invalid_utf8 = row();
    replace_once(invalid_utf8, "hello", std::string("\xc0\x80", 2));
    rejects([&] { session_requests(batch(invalid_utf8)); });
    const std::string valid_utf8 =
        "\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf"
        "\xee\x80\x80\xef\xbf\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf";
    auto boundaries = row();
    replace_once(boundaries, "\"owner\":\"o\"", "\"owner\":\"" + valid_utf8 + "\"");
    replace_once(boundaries, "\"hello\"", "\"" + valid_utf8 + "\"");
    auto parsed_boundaries = session_requests(batch(boundaries));
    require(parsed_boundaries[0].owner == valid_utf8 && parsed_boundaries[0].prompt == valid_utf8);
    for (const std::string& value : {
             std::string("\x80", 1), std::string("\xc0\x80", 2),
             std::string("\xc1\xbf", 2), std::string("\xe0\x80\x80", 3),
             std::string("\xed\xa0\x80", 3), std::string("\xed\xbf\xbf", 3),
             std::string("\xf0\x80\x80\x80", 4), std::string("\xf4\x90\x80\x80", 4),
             std::string("\xf5\x80\x80\x80", 4), std::string("\xff", 1),
             std::string("\xc2", 1), std::string("\xe1\x80", 2),
             std::string("\xf1\x80\x80", 3), std::string("\xe1\x41\x80", 3),
             std::string("\xf1\x80\x41\x80", 4)}) {
        for (const char* field : {"\"owner\":\"o\"", "\"prompt\":\"hello\""}) {
            auto bad = row();
            const std::string name = std::string(field).substr(0, std::string(field).find(':') + 1);
            replace_once(bad, field, name + "\"" + value + "\"");
            rejects([&] { session_requests(batch(bad)); });
        }
    }
    rejects([&] { session_requests(batch(row("reset", "00"))); });
    rejects([&] { session_requests(batch(row("split", "1", std::string(129, 'b')))); });
    require(session_requests(batch(row("split", "1", std::string(128, 'b'))))[0].branch.size() == 128);
    rejects([&] { session_requests("[]"); });
    rejects([&] { session_requests(batch(row()) + "x"); });
    rejects([&] { session_requests(batch(row()) + std::string(1, '\0')); });
    rejects([&] { session_requests(batch(row() + ",")); });
    rejects([&] { session_requests(std::string(8u * 1024 * 1024 + 1, ' ')); });
    std::string many;
    for (int i = 0; i < 32; ++i) { if (i) many += ','; many += row(); }
    require(session_requests(batch(many)).size() == 32);
    rejects([&] { session_requests(batch(many + "," + row())); });
}
