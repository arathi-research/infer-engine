#include "deep256_worker_io.hpp"

#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <linux/openat2.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

// The research host has the OpenSSL 3 runtime, not the development headers.
extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);

namespace replay31 {

std::string sha256(const void* bytes, size_t size) {
    unsigned char digest[32];
    if (!SHA256(static_cast<const unsigned char*>(bytes), size, digest))
        throw std::runtime_error("replay digest failed");
    constexpr char hex[] = "0123456789abcdef";
    std::string result(64, '0');
    size_t i = 0;
    for (unsigned char byte : digest) {
        result[i++] = hex[byte >> 4];
        result[i++] = hex[byte & 15];
    }
    return result;
}

namespace {
constexpr size_t total = 20050, split = 20017;
constexpr int32_t vocab = 248320;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct File {
    int fd;
    explicit File(int fd) : fd(fd) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (fd >= 0) close(fd); }
};

bool private_mode(const struct stat& st, mode_t mode) {
    return st.st_uid == geteuid() && (st.st_mode & 07777) == mode;
}

bool private_directory(int dir) {
    struct stat st;
    return fstat(dir, &st) == 0 && S_ISDIR(st.st_mode) && private_mode(st, 0700);
}

int open_directory() {
    const char* root = std::getenv("STRATA_REPLAY31_DIR");
    std::string_view path = root ? root : "";
    require(path.starts_with('/') && !path.ends_with('/') && !path.ends_with("/.") &&
            !path.ends_with("/..") && path.find("//") == path.npos &&
            path.find("/./") == path.npos && path.find("/../") == path.npos,
            "invalid replay directory");
    // Reject links in every component and keep using this directory inode.
    open_how how{};
    how.flags = O_DIRECTORY | O_RDONLY | O_CLOEXEC;
    how.resolve = RESOLVE_NO_SYMLINKS;
    return syscall(SYS_openat2, AT_FDCWD, root, &how, sizeof(how));
}

bool named_file(int dir, const char* name, int fd, struct stat& st) {
    struct stat entry;
    return fstat(fd, &st) == 0 && fstatat(dir, name, &entry, AT_SYMLINK_NOFOLLOW) == 0 &&
           st.st_dev == entry.st_dev && st.st_ino == entry.st_ino;
}

bool private_file(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_nlink == 1 && private_mode(st, 0600);
}

Input parse(std::string& raw) {
    Input in;
    size_t pos = 0;
    auto field = [&](char separator) {
        size_t end = raw.find(separator, pos);
        require(end != raw.npos && end > pos, "invalid replay header");
        auto value = std::string_view(raw).substr(pos, end - pos);
        pos = end + 1;
        return value;
    };
    require(field(' ') == "replay31-v1", "invalid replay version");
    in.arm = field(' ');
    require(in.arm == "C1" || in.arm == "T1" || in.arm == "S1" || in.arm == "R" ||
            in.arm == "S2" || in.arm == "T2" || in.arm == "C2" ||
            in.arm == "D1" || in.arm == "D2" || in.arm == "W1" || in.arm == "W2" ||
            in.arm == "B1" || in.arm == "B2" ||
            in.arm == "P1" || in.arm == "P2" || in.arm == "P3" || in.arm == "P4",
            "invalid replay arm");
    for (auto* hash : {&in.worker, &in.fixture, &in.build, &in.recipe, &in.render, &in.ids_sha}) {
        auto value = field(hash == &in.ids_sha ? '\n' : ' ');
        require(value.size() == 64 && value.find_first_not_of("0123456789abcdef") == value.npos,
                "invalid replay identity");
        *hash = value;
    }

    // Canonical decimals allow reusing the two newlines and spaces for the
    // compact JSON brackets and commas used by deep256_replay_fixture._bind.
    const size_t start = pos - 1;
    raw[start] = '[';
    size_t cut = 0;
    in.ids.reserve(total);
    for (size_t i = 1; i <= total; ++i) {
        const char* first = raw.data() + pos;
        const char* last = raw.data() + raw.size();
        int32_t id;
        auto [end, error] = std::from_chars(first, last, id);
        require(error == std::errc{} && end != last && *first != '-' &&
                (*first != '0' || end == first + 1) && id >= 0 && id < vocab &&
                *end == (i == total ? '\n' : ' '), "invalid replay token sequence");
        in.ids.push_back(id);
        pos = end - raw.data();
        if (i == split) cut = pos;
        raw[pos++] = i == total ? ']' : ',';
    }
    require(pos == raw.size() && sha256(raw.data() + start, pos - start) == in.ids_sha,
            "replay request drift");
    raw[cut] = ']';
    auto prefix = sha256(raw.data() + start, cut - start + 1);
    raw[cut] = '[';
    auto suffix = sha256(raw.data() + cut, pos - cut);
    // Epoch 28 plan pin, split and sorted keys must match the Python fixture.
    auto binding = "{\"ids\":\"" + in.ids_sha + "\",\"plan\":\""
                   "c9d885873375f1a7b695d5fee303a82126c27ab7b2b5c87b58431bf924d36fbf"
                   "\",\"prefix\":\"" + prefix + "\",\"render\":\"" + in.render +
                   "\",\"split\":" + std::to_string(split) + ",\"suffix\":\"" + suffix + "\"}";
    require(sha256(binding.data(), binding.size()) == in.fixture, "replay fixture drift");
    return in;
}

Input load(int dir) {
    require(private_directory(dir), "unavailable private replay directory");
    File file(openat(dir, "input.txt", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY));
    struct stat st;
    require(named_file(dir, "input.txt", file.fd, st) && private_file(st) && st.st_size > 0 &&
            size_t(st.st_size) <= 512 + 7 * total, "invalid private replay input");
    std::string raw(st.st_size, '\0');
    for (size_t offset = 0; offset < raw.size();) {
        ssize_t n = read(file.fd, raw.data() + offset, raw.size() - offset);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "short replay input");
        offset += n;
    }
    require(named_file(dir, "input.txt", file.fd, st) && private_file(st) &&
            size_t(st.st_size) == raw.size(), "changed replay input");
    return parse(raw);
}

struct Arm {
    File directory{open_directory()};
    Input request = load(directory.fd);
};

const Arm& arm() {
    static const Arm frozen;
    return frozen;
}

// Only leaf names are allowed. Keep staging names disjoint from observations.
bool stage(const char* filename, char (&part)[NAME_MAX + 1]) noexcept {
    std::string_view name = filename ? filename : "";
    if (name.empty() || name.front() == '.' || name.find('/') != name.npos ||
        name == "input.txt" || name.ends_with(".part") || name.size() > NAME_MAX - 5) return false;
    std::snprintf(part, sizeof(part), "%s.part", filename);
    return true;
}
} // namespace

const Input& input() { return arm().request; }

bool segmented() { return input().arm.front() != 'C'; }
bool captures() { return input().arm.front() == 'S' || input().arm == "R"; }

int open_private(const char* filename) {
    int dir = arm().directory.fd;
    char part[NAME_MAX + 1];
    struct stat st;
    require(stage(filename, part) && private_directory(dir) &&
            fstatat(dir, filename, &st, AT_SYMLINK_NOFOLLOW) < 0 && errno == ENOENT,
            "invalid or existing replay observation");
    int fd = openat(dir, part, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    require(fd >= 0, "cannot create replay observation");
    if (!named_file(dir, part, fd, st) || !private_file(st)) {
        abort_private(fd, filename);
        throw std::runtime_error("invalid private replay observation");
    }
    return fd;
}

void abort_private(int fd, const char* filename) noexcept {
    int dir = arm().directory.fd;
    char part[NAME_MAX + 1];
    struct stat st;
    if (stage(filename, part) && named_file(dir, part, fd, st)) unlinkat(dir, part, 0);
    close(fd);
}

void finish_private(int fd, const char* filename) {
    int dir = arm().directory.fd;
    char part[NAME_MAX + 1];
    struct stat st;
    if (!stage(filename, part) || !private_directory(dir) || !named_file(dir, part, fd, st) ||
        !private_file(st) || st.st_size == 0 || fsync(fd) != 0) {
        abort_private(fd, filename);
        throw std::runtime_error("cannot sync replay observation");
    }
    if (close(fd) != 0 || renameat2(dir, part, dir, filename, RENAME_NOREPLACE) != 0) {
        unlinkat(dir, part, 0);
        throw std::runtime_error("cannot publish replay observation");
    }
    require(fsync(dir) == 0, "cannot sync replay directory");
}

void write_private(const char* filename, std::string_view contents) {
    int fd = open_private(filename);
    while (!contents.empty()) {
        ssize_t n = write(fd, contents.data(), contents.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            abort_private(fd, filename);
            throw std::runtime_error("cannot write replay observation");
        }
        contents.remove_prefix(n);
    }
    finish_private(fd, filename);
}

} // namespace replay31
