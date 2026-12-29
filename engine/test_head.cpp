#include "head.hpp"
#include "config.hpp"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace infer;
namespace fs = std::filesystem;
const std::string binding(64, 'a');
void require(bool ok) { if (!ok) throw std::runtime_error("head test failed"); }
template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid head operation accepted");
}
struct Scratch {
    std::string dir = (fs::canonical(fs::temp_directory_path()) / "head-XXXXXX").string();
    int index = 0;
    Scratch() { require(::mkdtemp(dir.data()) != nullptr); }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
    std::string next() { return dir + '/' + std::to_string(++index); }
};
std::string contents(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
std::string unhex(const std::string& text) {
    std::string out;
    auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (std::size_t i = 0; i < text.size(); i += 2)
        out.push_back(static_cast<char>(digit(text[i]) * 16 + digit(text[i + 1])));
    return out;
}
void fixture(const std::string& path) {
    std::vector<float> logits(vocabulary_size, 0.0f);
    logits[17] = 1.0f;
    HeadRowWriter writer(path, binding);
    writer.row(1, 0, 17, 14, logits);
    writer.close();
}
void tests() {
    Scratch s;
    std::vector<float> row(vocabulary_size, 0.0f);
    auto path = s.next();
    for (auto bad : {std::string(63, 'a'), std::string(64, 'A'), std::string(64, 'g')})
        rejects([&] { HeadRowWriter w(path, bad); });
    rejects([&] { HeadRowWriter w(path + '\0' + "suffix", binding); });
    auto mask = ::umask(0777);
    HeadRowWriter w(path, binding);
    ::umask(mask);
    struct stat st{};
    require(::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 07777) == 0600);
    w.row(1, 0, 17, 14, row); // Every zero is an attained maximum.
    w.close();
    auto data = contents(path);
    require(data.size() == 124 && data.substr(0, 4) == "NHD1" && data.substr(4, 64) == binding &&
            data.substr(84, 32) == unhex("895365e27ed4255bccdcabe85bebf7c22aaaeebab375264d8e90eae30dc28399") &&
            data.substr(116, 8) == std::string("NEND\1\0\0\0", 8));
    rejects([&] { w.close(); });
    rejects([&] { w.row(1, 1, 0, 14, row); });
    rejects([&] { HeadRowWriter duplicate(path, binding); });
    auto symlink = s.next();
    fs::create_symlink(path, symlink);
    rejects([&] { HeadRowWriter alias(symlink, binding); });
    auto parent = s.next();
    fs::create_directory_symlink(s.dir, parent);
    rejects([&] { HeadRowWriter alias(parent + "/child", binding); });
    require(contents(path) == data);

    auto invalid = [&](std::uint64_t gen, std::int64_t pos, int pick, int type, std::span<const float> values) {
        auto p = s.next();
        HeadRowWriter bad(p, binding);
        rejects([&] { bad.row(gen, pos, pick, type, values); });
        rejects([&] { bad.close(); });
        require(contents(p).size() == 68);
    };
    invalid(0, 0, 0, 14, row);
    invalid(2, 0, 0, 14, row);
    invalid(1, -1, 0, 14, row);
    invalid(1, max_context, 0, 14, row);
    invalid(1, 0, -1, 14, row);
    invalid(1, 0, vocabulary_size, 14, row);
    invalid(1, 0, 0, 8, row);
    invalid(1, 0, 0, 14, std::span(row).first(row.size() - 1));
    row[1] = 1;
    invalid(1, 0, 0, 14, row);
    row[1] = std::numeric_limits<float>::quiet_NaN();
    invalid(1, 0, 0, 14, row);
    row[1] = std::numeric_limits<float>::infinity();
    invalid(1, 0, 0, 14, row);
    row[1] = -std::numeric_limits<float>::infinity();
    invalid(1, 0, 0, 14, row);
    row[1] = 0;
    {
        auto p = s.next();
        HeadRowWriter late(p, binding);
        late.row(1, 0, 0, 14, row);
        rejects([&] { late.row(1, 2, 0, 14, row); });
        rejects([&] { late.close(); });
        require(contents(p).size() == 116);
    }
    {
        auto p = s.next();
        HeadRowWriter sequence(p, binding);
        sequence.row(1, 0, 0, 14, row);
        sequence.row(1, 1, 0, 14, row);
        sequence.row(2, 0, 0, 14, row);
        sequence.close();
        require(contents(p).size() == 76 + 3 * 48);
    }
    {
        auto p = s.next();
        HeadRowWriter empty(p, binding);
        rejects([&] { empty.close(); });
        require(contents(p).size() == 68);
    }
    {
        auto p = s.next();
        HeadRowWriter late(p, binding);
        late.row(1, 0, 0, 14, row);
        struct rlimit old{};
        require(::getrlimit(RLIMIT_FSIZE, &old) == 0);
        auto previous = std::signal(SIGXFSZ, SIG_IGN);
        struct rlimit limit = old;
        limit.rlim_cur = 126;
        require(::setrlimit(RLIMIT_FSIZE, &limit) == 0);
        rejects([&] { late.row(1, 1, 0, 14, row); });
        require(::setrlimit(RLIMIT_FSIZE, &old) == 0);
        std::signal(SIGXFSZ, previous);
        rejects([&] { late.close(); });
        require(contents(p).size() == 126);
    }
    {
        auto p = s.next();
        HeadRowWriter late(p, binding);
        late.row(1, 0, 0, 14, row);
        struct rlimit old{};
        require(::getrlimit(RLIMIT_FSIZE, &old) == 0);
        auto previous = std::signal(SIGXFSZ, SIG_IGN);
        struct rlimit limit = old;
        limit.rlim_cur = 116;
        require(::setrlimit(RLIMIT_FSIZE, &limit) == 0);
        rejects([&] { late.close(); });
        require(::setrlimit(RLIMIT_FSIZE, &old) == 0);
        std::signal(SIGXFSZ, previous);
        rejects([&] { late.close(); });
        require(contents(p).size() == 116);
    }
}
}
int main(int argc, char** argv) {
    if (argc > 2) return 2;
    try {
        tests();
        if (argc == 2) fixture(argv[1]);
    } catch (...) { return 1; }
    return 0;
}
