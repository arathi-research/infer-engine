#pragma once

#include <cstddef>

namespace infer {

// One immutable snapshot on the active CUDA device. Use its owning device and
// serialize calls with each other and with Model work on the same live state.
// A live pointer must address the complete GDN payload.
class GdnSnapshot final {
public:
    static constexpr std::size_t payload_bytes = 65863680;
    static constexpr std::size_t storage_bytes = 65994756;

    static void self_test();
    explicit GdnSnapshot(const void* live);
    ~GdnSnapshot() noexcept;
    GdnSnapshot(const GdnSnapshot&) = delete;
    GdnSnapshot& operator=(const GdnSnapshot&) = delete;

    // Validate before writing any live state for a restore. restore() checks
    // both the source tags and exact destination bytes again after the copy.
    void validate() const;
    void restore(void* live) const;

private:
    void* storage_;
    int device_;
};

} // namespace infer
