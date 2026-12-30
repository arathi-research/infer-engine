#include "head.hpp"
#include "config.hpp"

#include <openssl/evp.h>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <limits>
#include <linux/openat2.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace infer {
namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
void put32(unsigned char* p, std::uint32_t x) {
    for (int i = 0; i != 4; ++i) p[i] = static_cast<unsigned char>(x >> (8 * i));
}
}

HeadRowWriter::HeadRowWriter(const std::string& path, const std::string& binding) {
    if (binding.size() != 64 || binding.find_first_not_of("0123456789abcdef") != std::string::npos ||
        path.empty() || path.find('\0') != std::string::npos)
        throw std::runtime_error("invalid head output parameters");
    open_how how{};
    how.flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW;
    how.mode = 0600;
    how.resolve = RESOLVE_NO_SYMLINKS;
    fd_ = static_cast<int>(::syscall(SYS_openat2, AT_FDCWD, path.c_str(), &how, sizeof(how)));
    if (fd_ < 0) throw std::runtime_error("cannot create private head file");
    try {
        if (::fchmod(fd_, 0600) != 0) throw std::runtime_error("cannot secure head file");
        std::array<char, 68> header{};
        header[0] = 'N'; header[1] = 'H'; header[2] = 'D'; header[3] = '1';
        binding.copy(header.data() + 4, 64);
        write_bytes(header.data(), header.size());
    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
    }
}
HeadRowWriter::~HeadRowWriter() { if (fd_ >= 0) ::close(fd_); }

void HeadRowWriter::write_bytes(const void* data, std::size_t size) {
    ssize_t n;
    do { n = ::write(fd_, data, size); } while (n < 0 && errno == EINTR);
    if (n != static_cast<ssize_t>(size)) throw std::runtime_error("incomplete head write");
}

void HeadRowWriter::row(std::uint64_t generation, std::int64_t position, std::int32_t pick,
                        int type, std::span<const float> logits) {
    if (failed_ || closed_) throw std::runtime_error("head writer unavailable");
    failed_ = true;
    if (count_ >= 8192 || generation == 0 || generation > UINT32_MAX || position < 0 ||
        position >= max_context || pick < 0 || pick >= vocabulary_size || type != 14 ||
        logits.size() != vocabulary_size ||
        !((generation == generation_ && position == next_position_) ||
          (generation == generation_ + 1 && position == 0)))
        throw std::runtime_error("invalid head row metadata");
    const float selected = logits[static_cast<std::size_t>(pick)];
    if (!std::isfinite(selected)) throw std::runtime_error("nonfinite head row");
    for (float value : logits)
        if (!std::isfinite(value) || value > selected)
            throw std::runtime_error("invalid head row or greedy pick");
    std::array<unsigned char, 48> record{};
    put32(record.data(), static_cast<std::uint32_t>(generation));
    put32(record.data() + 4, static_cast<std::uint32_t>(position));
    put32(record.data() + 8, static_cast<std::uint32_t>(pick));
    put32(record.data() + 12, 14);
    unsigned int length = 0;
    if (EVP_Digest(logits.data(), logits.size_bytes(), record.data() + 16, &length, EVP_sha256(), nullptr) != 1 || length != 32)
        throw std::runtime_error("head digest failed");
    write_bytes(record.data(), record.size());
    ++count_;
    generation_ = generation;
    next_position_ = position + 1;
    failed_ = false;
}

void HeadRowWriter::close() {
    if (failed_ || closed_) throw std::runtime_error("head writer unavailable");
    failed_ = true;
    if (!count_) throw std::runtime_error("empty head file");
    std::array<unsigned char, 8> end{'N','E','N','D'};
    put32(end.data() + 4, count_);
    write_bytes(end.data(), end.size());
    if (::fsync(fd_) != 0) throw std::runtime_error("head sync failed");
    int fd = fd_;
    fd_ = -1;
    if (::close(fd) != 0) throw std::runtime_error("head close failed");
    closed_ = true;
    failed_ = false;
}
}
