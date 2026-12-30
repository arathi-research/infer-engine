#include "boundary.hpp"

#include <array>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace infer;
namespace fs = std::filesystem;
const std::string binding(64, 'a');
constexpr auto routes = [] {
    std::array<std::uint16_t, 40 * 8 * 8> words{};
    for (std::size_t i = 0; i < words.size(); ++i) words[i] = i % 8 + (i % 2) * 256;
    return words;
}();
constexpr auto row = std::span(routes).first(40 * 8);
const Completion length_one{{10}, "length", -1};

void require(bool ok) {
    if (!ok) throw std::runtime_error("boundary test failed");
}

template <class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid boundary event");
}

struct Scratch {
    std::string dir = (fs::canonical(fs::temp_directory_path()) / "boundary-XXXXXX").string();
    int index = 0;
    Scratch() { require(::mkdtemp(dir.data()) != nullptr); }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
    std::string next() { return dir + '/' + std::to_string(++index); }
};

std::string contents(const std::string& path) {
    std::ifstream in(path);
    require(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void one(BoundarySink& sink, std::int64_t position = 0, std::int32_t input = 1,
         std::int32_t pick = 10, std::span<const std::uint16_t> words = row) {
    sink.window(position, {&input, 1}, {&pick, 1}, words);
}

void complete(BoundarySink& sink) {
    sink.begin(1, 3, 1, 1);
    one(sink);
    sink.fence(length_one, 1, 10);
}

void private_file(Scratch& scratch) {
    auto path = scratch.next();
    for (const auto& bad : {binding.substr(1), binding + "0", std::string(64, 'A'),
                            std::string(64, 'g'), std::string(64, '\0')}) {
        rejects([&] { BoundaryFile file(path, bad); });
        require(!fs::exists(path));
    }
    rejects([&] { BoundaryFile file(path + '\0' + "suffix", binding); });
    require(!fs::exists(path));
    auto mask = ::umask(0777);
    BoundaryFile file(path, binding);
    ::umask(mask);
    struct stat status{};
    require(::stat(path.c_str(), &status) == 0 && S_ISREG(status.st_mode) &&
            (status.st_mode & 07777) == 0600);
    complete(file);
    file.close();
    auto original = contents(path);
    rejects([&] { BoundaryFile duplicate(path, binding); });
    auto link = scratch.next();
    fs::create_symlink(path, link);
    rejects([&] { BoundaryFile alias(link, binding); });
    require(contents(path) == original);
    auto dangling = scratch.next(), absent = scratch.next();
    fs::create_symlink(absent, dangling);
    rejects([&] { BoundaryFile alias(dangling, binding); });
    auto parent = scratch.next();
    fs::create_directory_symlink(scratch.dir, parent);
    rejects([&] { BoundaryFile alias(parent + "/child", binding); });
    require(!fs::exists(absent) && !fs::exists(scratch.dir + "/child"));
}

void records(Scratch& scratch) {
    auto path = scratch.next();
    BoundaryFile file(path, binding);
    file.begin(1, 3, 2, 1);
    one(file);
    one(file, 1, 10, 11);
    file.fence({{10, 11}, "length", -1}, 2, 11);  // exact context tie
    file.begin(2, 3, 9, 2);
    const std::int32_t prompt[] = {7, end_of_text}, picks[] = {9, end_of_turn};
    file.window(0, prompt, picks, std::span(routes).first(2 * row.size()));
    file.fence({{}, "stop", end_of_turn}, 2, -1);
    file.begin(3, 3, 9, 2);
    file.window(0, prompt, prompt, std::span(routes).first(2 * row.size()));
    file.fence({{}, "stop", end_of_text}, 2, -1);
    file.begin(4, 3, 9, 1);
    one(file);
    one(file, 1, 10, 11);
    file.fence({{10, 11}, "context", -1}, 2, 11);
    file.close();
    rejects([&] { file.close(); });
    rejects([&] { file.begin(5, 3, 1, 1); });

    std::ifstream in(path);
    std::int64_t previous = 0;
    auto record = [&](std::string prefix) {
        std::string line;
        require(std::getline(in, line).good() && line.size() + 1 <= 16384);
        prefix += R"(,"ns":)";
        require(line.starts_with(prefix) && line.back() == '}');
        std::int64_t ns = -1;
        auto end = line.data() + line.size() - 1;
        auto parsed = std::from_chars(line.data() + prefix.size(), end, ns);
        require(parsed.ec == std::errc{} && parsed.ptr == end && ns >= previous);
        previous = ns;
    };
    std::string encoded;
    for (int i = 0; i < 40; ++i) encoded += "00000101000201030004010500060107";
    record(R"({"event":"open","version":1,"binding":")" + binding + '"');
    record(R"({"event":"begin","generation":1,"context":3,"max_tokens":2,"prompt_tokens":1)");
    record(R"({"event":"window","generation":1,"phase":"prompt","position":0,"width":1,"inputs":[1],"picks":[10],"commit":1,"routes":")" + encoded + '"');
    record(R"({"event":"window","generation":1,"phase":"decode","position":1,"width":1,"inputs":[10],"picks":[11],"commit":1,"routes":")" + encoded + '"');
    record(R"({"event":"fence","generation":1,"committed":2,"pending":11,"finish_reason":"length","stop_id":null)");
    for (int g : {2, 3}) {
        auto generation = std::to_string(g);
        auto stop = std::to_string(g == 2 ? end_of_turn : end_of_text);
        record(R"({"event":"begin","generation":)" + generation + R"(,"context":3,"max_tokens":9,"prompt_tokens":2)");
        record(R"({"event":"window","generation":)" + generation + R"(,"phase":"prompt","position":0,"width":2,"inputs":[7,248044],"picks":[)" +
               (g == 2 ? "9," : "7,") + stop + R"(],"commit":2,"routes":")" + encoded + encoded + '"');
        record(R"({"event":"fence","generation":)" + generation + R"(,"committed":2,"pending":null,"finish_reason":"stop","stop_id":)" + stop);
    }
    record(R"({"event":"begin","generation":4,"context":3,"max_tokens":9,"prompt_tokens":1)");
    record(R"({"event":"window","generation":4,"phase":"prompt","position":0,"width":1,"inputs":[1],"picks":[10],"commit":1,"routes":")" + encoded + '"');
    record(R"({"event":"window","generation":4,"phase":"decode","position":1,"width":1,"inputs":[10],"picks":[11],"commit":1,"routes":")" + encoded + '"');
    record(R"({"event":"fence","generation":4,"committed":2,"pending":11,"finish_reason":"context","stop_id":null)");
    record(R"({"event":"close","requests":4)");
    require(in.peek() == std::char_traits<char>::eof());
}

void invalid_events(Scratch& scratch) {
    auto invalid = [&](auto event) {
        auto path = scratch.next();
        BoundaryFile file(path, binding);
        rejects([&] { event(file); });
        rejects([&] { file.close(); });
        require(contents(path).find("\"close\"") == std::string::npos);
    };
    invalid([](auto& f) { f.close(); });
    invalid([](auto& f) { one(f); });
    invalid([](auto& f) { f.begin(2, 3, 1, 1); });
    invalid([](auto& f) { f.begin(1, 3, 1, 0); });
    invalid([](auto& f) { f.begin(1, 3, 1, 3); });
    invalid([](auto& f) { f.begin(1, 3, 0, 1); });
    invalid([](auto& f) { f.begin(1, max_context + 1, 1, 1); });
    invalid([](auto& f) { f.begin(1, 3, 1, 1); f.begin(2, 3, 1, 1); });
    invalid([](auto& f) { complete(f); f.begin(1, 3, 1, 1); });
    invalid([](auto& f) { complete(f); f.fence(length_one, 1, 10); });
    invalid([](auto& f) { f.begin(1, 3, 1, 1); one(f); f.close(); });
    invalid([](auto& f) { f.begin(1, 3, 2, 1); one(f); f.fence(length_one, 1, 10); });
    invalid([](auto& f) { f.begin(1, 3, 2, 1); one(f); one(f, 1, 9); });
    invalid([](auto& f) { f.begin(1, 3, 1, 2); one(f); });
    invalid([](auto& f) {
        f.begin(1, 20, 1, 9);
        std::int32_t ids[9]{};
        f.window(0, ids, ids, routes);
    });
    auto first = [&](auto event) {
        invalid([&](auto& f) { f.begin(1, 3, 1, 1); event(f); });
    };
    first([](auto& f) { one(f, 1); });
    first([](auto& f) { one(f, 0, -1); });
    first([](auto& f) { one(f, 0, 1, vocabulary_size); });
    first([](auto& f) { std::int32_t id = 1; f.window(0, {&id, 1}, {}, row); });
    first([](auto& f) { one(f, 0, 1, 10, row.subspan(1)); });
    first([](auto& f) { one(f, 0, 1, 10, routes); });
    for (int bad : {512, 257}) {
        auto words = routes;
        words[0] = bad;
        first([&](auto& f) { one(f, 0, 1, 10, std::span(words).first(row.size())); });
    }
    invalid([](auto& f) {
        complete(f);
        f.begin(2, 3, 1, 1);
        auto words = routes;
        words[0] = 256;
        one(f, 0, 1, 10, std::span(words).first(row.size()));
    });
    first([](auto& f) { one(f); one(f, 1, 10); });
    first([](auto& f) { one(f); f.fence(length_one, 2, 10); });
    first([](auto& f) { one(f); f.fence(length_one, 1, -1); });
    first([](auto& f) { one(f); f.fence({{11}, "length", -1}, 1, 10); });
    first([](auto& f) { one(f); f.fence({{10}, "context", -1}, 1, 10); });
    first([](auto& f) { one(f, 0, 1, end_of_text); f.fence({{}, "stop", end_of_turn}, 1, -1); });
}

int next_fd() {
    int fd = ::dup(STDERR_FILENO);
    require(fd >= 0 && ::close(fd) == 0);
    return fd;
}

// A real regular-file short write, scoped to this single-threaded test process.
template <class F> void short_write(const std::string& path, F write) {
    auto size = fs::exists(path) ? fs::file_size(path) : 0;
    struct rlimit saved{};
    require(::getrlimit(RLIMIT_FSIZE, &saved) == 0);
    struct rlimit limit{size + 1, saved.rlim_max};
    auto handler = std::signal(SIGXFSZ, SIG_IGN);
    require(handler != SIG_ERR && ::setrlimit(RLIMIT_FSIZE, &limit) == 0);
    rejects(write);
    require(::setrlimit(RLIMIT_FSIZE, &saved) == 0 && std::signal(SIGXFSZ, handler) != SIG_ERR);
    require(fs::file_size(path) == size + 1);
}

void teardown(Scratch& scratch) {
    int fd = next_fd();
    auto path = scratch.next();
    short_write(path, [&] { BoundaryFile file(path, binding); });
    require(next_fd() == fd);
    path = scratch.next();
    {
        BoundaryFile file(path, binding);
        file.begin(1, 3, 1, 1);
        short_write(path, [&] { one(file); });
        rejects([&] { one(file); });
        rejects([&] { file.close(); });
    }
    require(next_fd() == fd && contents(path).back() == '{');
    path = scratch.next();
    {
        BoundaryFile file(path, binding);
        complete(file);
        short_write(path, [&] { file.close(); });
        rejects([&] { file.close(); });
    }
    require(next_fd() == fd && contents(path).back() == '{');
    for (bool fenced : {false, true}) {
        path = scratch.next();
        {
            BoundaryFile file(path, binding);
            file.begin(1, 3, 1, 1);
            one(file);
            if (fenced) file.fence(length_one, 1, 10);
        }
        auto data = contents(path);
        require(next_fd() == fd && (data.find("\"fence\"") != std::string::npos) == fenced);
        require(data.find("\"close\"") == std::string::npos);
    }
    BoundaryFile fresh(scratch.next(), binding);
    complete(fresh);
    fresh.close();
    require(next_fd() == fd);
}

void byte_budget(Scratch& scratch) {
    auto path = scratch.next();
    BoundaryFile file(path, binding);
    file.begin(1, max_context, 1, 30000);
    std::int32_t ids[8]{};
    rejects([&] {
        for (int pos = 0; pos < 30000; pos += 8) file.window(pos, ids, ids, routes);
    });
    rejects([&] { file.close(); });
    constexpr std::size_t limit = 32 * 1024 * 1024;
    auto size = fs::file_size(path);
    require(size > limit - 16384 && size <= limit);
    std::ifstream in(path);
    in.seekg(-1, std::ios::end);
    require(in.get() == '\n');
}
}  // namespace

int main() {
    try {
        Scratch scratch;
        private_file(scratch);
        records(scratch);
        invalid_events(scratch);
        teardown(scratch);
        byte_budget(scratch);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
