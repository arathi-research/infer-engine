#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace replay31 {

struct Input {
    std::string arm, worker, fixture, build, recipe, render, ids_sha;
    std::vector<int32_t> ids;
};

// One frozen request and one pinned private directory per worker process.
const Input& input();
bool segmented();
bool captures();
std::string sha256(const void* bytes, size_t size);
void write_private(const char* filename, std::string_view contents);

// Stream to an exclusive 0600 staging file in the same directory. Pass the
// same basename to finish (sync and publish) or abort (discard). Both consume
// the descriptor, even if publication fails.
[[nodiscard]] int open_private(const char* filename);
void finish_private(int fd, const char* filename);
void abort_private(int fd, const char* filename) noexcept;

} // namespace replay31
