#pragma once

#include "prefix_store.hpp"
#include "session_image.hpp"

#include <new>
#include <stdexcept>

namespace infer {

// A process-local cache for one Model and its serialized caller. The caller
// owns the token tape and cursor, and must discard the Model on a device error.
class SessionCache final {
public:
    explicit SessionCache(Model& model, std::size_t cap) : images_(model), store_(cap) {}

    // The caller has fenced exactly prefix.size() committed tokens. Always
    // take a fresh image; a failed replacement cannot expose the old image.
    bool capture(const PrefixScope& scope, std::span<const std::int32_t> prefix) {
        transferred_ = 0;
        require_usable();
        if (prefix.empty() || prefix.size() >= max_context) return cold();
        store_.retire(scope, prefix);
        const auto next = static_cast<std::int64_t>(prefix.size());
        bool attempted = false;
        bool published = false;
        try {
            const auto charge = images_.capture_bytes(scope.generation, next);
            published = store_.publish_capture(scope, prefix, charge, [&](std::size_t total) {
                attempted = true;
                return images_.capture(scope.generation, next, charge, total - charge);
            });
        } catch (const std::bad_alloc&) {
            if (!images_.usable()) {
                invalidate();
                throw;
            }
        } catch (...) {
            invalidate();
            throw;
        }
        // Only a capture that ran can supply fresh transfer accounting, even
        // if the completed image could not be retained.
        if (attempted) transferred_ = images_.transferred();
        return published || cold();
    }

    // Only call after a successful explicit Model reset. On hit the caller
    // publishes cut as its next input position and runs the remaining suffix.
    bool restore(const PrefixScope& scope, std::span<const std::int32_t> full, std::size_t cut) {
        transferred_ = 0;
        require_usable();
        auto lease = store_.lookup(scope, full, cut);
        if (!lease) return false;
        auto result = ImageRestore::incompatible;
        try {
            std::string error;
            result = images_.restore(lease.image(), scope.generation, static_cast<std::int64_t>(cut), &error);
            if (result == ImageRestore::discard_session) throw std::runtime_error("session image: " + error);
        } catch (const std::bad_alloc&) {
            if (!images_.usable()) {
                invalidate();
                throw;
            }
        } catch (...) {
            invalidate();
            throw;
        }

        // The image was either never submitted (safe rejection) or the full
        // restore and readback completed behind a device fence. On failure
        // above the entry stays unfenced and charged in the poisoned cache.
        lease = {};
        store_.fence();
        if (result != ImageRestore::restored) return cold();
        transferred_ = images_.transferred();
        return true;
    }

    void invalidate() {
        transferred_ = 0;
        store_.invalidate();
    }

    std::size_t bytes() const noexcept { return store_.bytes(); }
    std::size_t transferred() const noexcept { return transferred_; }

private:
    void require_usable() const {
        if (!images_.usable()) throw std::runtime_error("session image: destination session must be discarded");
    }

    bool cold() {
        store_.invalidate();
        return false;
    }

    SessionImages images_;
    PrefixStore<SessionImage> store_;
    std::size_t transferred_ = 0;
};

} // namespace infer
