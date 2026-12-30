#pragma once

#include "image_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace infer {
class Model;
class SessionImages;
class GdnSnapshot;

// Immutable process-local storage. The payload is meaningful only to the
// SessionImages instance that captured it; a handle may outlive that instance.
class SessionImage final {
public:
    std::size_t bytes() const noexcept { return charged_bytes_; }
    std::uint64_t generation() const noexcept { return stamp_.generation; }
    std::int64_t next_position() const noexcept { return stamp_.next; }

private:
    friend class SessionImages;
    struct Owner;
    SessionImage(std::shared_ptr<const Owner>, const image_detail::Stamp&, std::size_t charged_bytes,
                 std::size_t payload_bytes);

    std::shared_ptr<const Owner> owner_;
    image_detail::Stamp stamp_;
    std::size_t charged_bytes_, payload_bytes_;
    std::unique_ptr<std::byte[]> payload_;
    std::shared_ptr<const GdnSnapshot> gdn_;
    std::uint64_t checksum_ = 0;
};

enum class ImageRestore { restored, incompatible, discard_session };

// One serialized caller, one live Model, on the Model's CUDA device. Keep the
// Model alive for this object's lifetime. No draft, KV remapping, partial commits,
// concurrent writes or uncommitted verifier staging. The caller waits for successful
// commits and supplies the absolute next input position (>0, excluding pending picks).
class SessionImages final {
public:
    SessionImages(Model&, bool device_gdn);
    SessionImages(const SessionImages&) = delete;
    SessionImages& operator=(const SessionImages&) = delete;

    // Exact image charge at this position without allocation or eviction.
    // Zero means the extent or session layout cannot be captured.
    std::size_t capture_bytes(std::uint64_t generation, std::int64_t next_position) const;

    // byte_cap bounds the new image's charged bytes(). The caller accounts for
    // all outstanding handles; metadata_bytes is the extra host allocation it
    // will need to retain this particular image. A safe rejection returns null.
    // Device errors poison the session and throw.
    std::shared_ptr<const SessionImage> capture(std::uint64_t generation, std::int64_t next_position,
                                                std::size_t byte_cap, std::size_t metadata_bytes = 0);

    // The destination may contain stale sequence data: all defined bytes are
    // overwritten and read back. Incompatible writes nothing. On restored, the
    // caller may publish next_position as its cursor and restore its own tape,
    // token and pending metadata. On discard_session, destroy the Model/session
    // and don't continue inference or retry on it, even with a different image.
    ImageRestore restore(const SessionImage&, std::uint64_t generation, std::int64_t next_position,
                         std::string* error = nullptr);
    bool usable() const noexcept { return usable_; }
    // Actual CUDA copy bytes (both directions on restore), excluding host metadata.
    std::size_t transferred() const noexcept { return transferred_; }
    std::size_t gdn_device_bytes() const noexcept;
    std::size_t gdn_d2d_bytes() const noexcept { return gdn_d2d_bytes_; }
    std::size_t gdn_status_bytes() const noexcept { return gdn_status_bytes_; }

private:
    Model& model_;
    std::shared_ptr<const SessionImage::Owner> owner_;
    int device_;
    std::size_t transferred_ = 0, gdn_d2d_bytes_ = 0, gdn_status_bytes_ = 0;
    bool device_gdn_;
    std::weak_ptr<const GdnSnapshot> resident_gdn_;
    bool usable_ = true;
};
} // namespace infer
