// Binary witness owned by the serial serve thread in the private Linux verifier experiment.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace deep256_verifier_tape {

class Tape {
public:
    static constexpr int prompt_n = 193, width = 6, vocab = 248320;

    Tape() = default;
    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;
    ~Tape() { if (file_) std::fclose(file_); }

    bool enabled() const { return path_ != nullptr; }

    static void require(bool ok, const char* reason) {
        if (ok) return;
        std::fprintf(stderr, "deep256 fixed: error %s\n", reason);
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }

    void check_environment() const {
        const char* fixed = std::getenv("STRATA_SPEC_FIXED");
        const char* taps = std::getenv("STRATA_TAP_FILE");
        const char* layers = std::getenv("STRATA_TAP_LAYERS");
        require(*path_ && fixed && std::strcmp(fixed, "1") == 0 && taps && *taps && layers &&
                std::strcmp(layers, "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38") == 0,
                "environment");
        for (const char* key : {"STRATA_LOGITS_DUMP", "STRATA_LOGPOS", "STRATA_FOLLOW_LOGPOS",
                                "STRATA_FOLLOW_DIR", "STRATA_DUMP_TOKENS_DIR", "STRATA_DUMP_FIRST_LOGITS",
                                "STRATA_SPEC_TRACE", "STRATA_DBG_NAN"})
            require(!std::getenv(key), "conflicting diagnostic");
    }

    // Serve's native STRATA_FOLLOW substitution still consumes this vector. Read it strictly and once.
    static std::vector<std::vector<int32_t>> read_follow(const std::vector<int64_t>& eos_ids) {
        const char* path = std::getenv("STRATA_FOLLOW");
        require(path && *path, "missing follow recipe");
        std::ifstream in(path, std::ios::binary);
        char data[max_follow * 7 + 1];  // at most six digits and a separator per ID, plus one overflow byte
        in.read(data, sizeof data);
        require(in.eof() && !in.bad() && in.gcount() > 0, "follow recipe size or read");
        const char* end = data + in.gcount();
        if (end[-1] == '\n') --end;
        std::vector<std::vector<int32_t>> sets(1);
        auto& ids = sets.front();
        ids.reserve(max_follow);
        for (const char* at = data; at != end;) {
            int32_t id = -1;
            const auto parsed = std::from_chars(at, end, id);
            require(*at >= '0' && *at <= '9' && parsed.ec == std::errc{} && valid_id(id) &&
                    ids.size() < max_follow, "follow recipe ID");
            at = parsed.ptr;
            const bool stop = id == 248044 || id == eos ||
                              std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
            if (at == end) require(id == eos, "follow recipe missing EOS");
            else {
                require(!stop && *at == ',' && at + 1 != end, "follow recipe delimiter or early EOS");
                ++at;
            }
            ids.push_back(id);
        }
        require(ids.size() >= 12 && std::find(eos_ids.begin(), eos_ids.end(), eos) != eos_ids.end(),
                "follow recipe length or stop mode");
        return sets;
    }

    void claim(const std::vector<int64_t>& prompt) {
        require(!claimed_ && prompt.size() == prompt_n &&
                std::all_of(prompt.begin(), prompt.end(), valid_id), "expected one fixed prompt");
        claimed_ = true;
        anchor_ = static_cast<int32_t>(prompt.back());
    }

    void open_rows(const std::vector<int32_t>* follow, int64_t max_new) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const uint32_t one = 1;
        require(*reinterpret_cast<const unsigned char*>(&one) == 1, "little-endian host required");
        require(follow && max_new >= static_cast<int64_t>(follow->size()), "follow recipe or decode cap");
        follow_ = follow;
        const int fd = open(path_, O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        require(fd >= 0, "create rows");
        file_ = fdopen(fd, "wb");
        require(file_, "open rows");
        row_.reset(new float[vocab]);
        write("FVR1", 4);
        words(prompt_n, length(), vocab);
    }

    void force(int& t, bool& from_sfx, int32_t* suffix) const {
        require(produced_ < length(), "window past EOS");
        from_sfx = windows_ != 0;
        t = from_sfx ? width : 1;
        for (int j = 0; j < t - 1; ++j) suffix[j] = draft(j);
    }

    void begin(int64_t p, int t, const int32_t* ids, int64_t produced) const {
        require(p == prompt_n - 1 + produced_ && produced == produced_ && t == (windows_ ? width : 1) &&
                ids[0] == (windows_ ? (*follow_)[produced_ - 1] : anchor_), "window boundary or anchor");
        for (int j = 0; j < t - 1; ++j) require(ids[j + 1] == draft(j), "window draft");
        require(std::fprintf(stderr, "deep256 fixed: begin %d %d %d\n", windows_, static_cast<int>(p), t) >= 0 &&
                std::fflush(stderr) == 0, "begin marker");
    }

    template <class Verifier>
    void record(const Verifier& ver, int64_t p, int t, const int32_t* input, const int32_t* picks) {
        words(windows_, p, t, expected());
        for (int i = 0; i < t; ++i) {
            require(valid_id(picks[i]) && ver.copy_logits(i, row_.get()), "verifier pick or logit copy");
            words(input[i], picks[i]);
            write(row_.get(), vocab * sizeof(float));
        }
    }

    void check_commit(int k, const int32_t* forced) const {
        require(k == expected() && std::equal(forced, forced + k, follow_->data() + produced_), "clipped commit");
    }

    void committed(int k, int64_t emitted, bool stopped) {
        require(emitted == produced_ + k && stopped == (emitted == length()), "emitted count or EOS");
        require(std::fprintf(stderr, "deep256 fixed: commit %d %d\n", windows_, k) >= 0 &&
                std::fflush(stderr) == 0, "commit marker");
        produced_ += k;
        ++windows_;
    }

    void complete() {
        require(produced_ == length(), "incomplete tape");
        write("DONE", 4);
        words(windows_, produced_);
        require(std::fflush(file_) == 0 && std::fclose(file_) == 0, "finish rows");
        file_ = nullptr;
    }

private:
    static constexpr int eos = 248046, max_follow = 256;

    static bool valid_id(int64_t id) { return id >= 0 && id < vocab; }
    int length() const { return static_cast<int>(follow_->size()); }
    int expected() const { return std::min(length() - produced_, windows_ == 0 ? 1 : windows_ % 2 ? width : 3); }
    int32_t draft(int j) const {
        const int at = produced_ + j;
        if (at >= length()) return follow_->front();
        const int32_t id = (*follow_)[at];
        return windows_ % 2 == 0 && j == 2 ? (id + 1) % vocab : id;
    }

    void write(const void* data, size_t size) const {
        require(std::fwrite(data, 1, size, file_) == size, "write rows");
    }

    template <class... Number>
    void words(Number... numbers) const {
        const uint32_t data[] = {static_cast<uint32_t>(numbers)...};
        write(data, sizeof data);
    }

    const char* const path_ = std::getenv("STRATA_FIXED_ROWS");
    const std::vector<int32_t>* follow_ = nullptr;
    std::FILE* file_ = nullptr;
    std::unique_ptr<float[]> row_;
    int32_t anchor_ = 0;
    int windows_ = 0, produced_ = 0;
    bool claimed_ = false;
};

} // namespace deep256_verifier_tape
