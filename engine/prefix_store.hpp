#pragma once

#include "config.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace infer {

// All fields are exact identities, not abbreviated hashes. In particular revision
// must identify the current repository contents, including any dirty changes.
struct PrefixScope {
    std::string owner, workspace, revision, model, config, render, kv_layout, branch;
    std::uint64_t generation = 0;
    bool operator==(const PrefixScope&) const = default;
};

// Image supplies bytes(), generation(), and next_position(). Handles own the
// original immutable image; no image bytes are copied by this store. Serialize
// store operations and external ownership changes. Publish only after the device fence.
template <class Image>
class PrefixStore {
    using Fields = std::array<std::string_view, 8>;
    static Fields fields(const PrefixScope& s) {
        return {s.owner, s.workspace, s.revision, s.model, s.config, s.render, s.kv_layout, s.branch};
    }

    struct Entry {
        Entry(const Fields& source, std::uint64_t gen, std::span<const std::int32_t> prefix,
              std::size_t scope_bytes, std::size_t charged, std::shared_ptr<const Image> value)
            : scope(std::make_unique_for_overwrite<char[]>(scope_bytes)),
              token_storage(std::make_unique_for_overwrite<std::int32_t[]>(prefix.size())),
              tokens(token_storage.get(), prefix.size()), generation(gen), charge(charged), image(std::move(value)) {
            auto* next = scope.get();
            for (std::size_t i = 0; i < source.size(); ++i) {
                identity[i] = {next, source[i].size()};
                next = std::copy(source[i].begin(), source[i].end(), next);
            }
            std::copy(prefix.begin(), prefix.end(), token_storage.get());
        }

        bool matches(const Fields& scope_fields, std::uint64_t gen, std::span<const std::int32_t> prefix) const {
            return visible && generation == gen && tokens.size() == prefix.size() && identity == scope_fields &&
                   std::equal(tokens.begin(), tokens.end(), prefix.begin());
        }

        std::unique_ptr<char[]> scope;
        std::unique_ptr<std::int32_t[]> token_storage;
        Fields identity;
        std::span<const std::int32_t> tokens;
        std::uint64_t generation;
        std::size_t charge;
        std::shared_ptr<const Image> image;
        bool visible = true;
        bool fenced = true;
    };
    // Two exact-sized metadata arrays plus Entry and conservative allocation
    // overhead (shared ownership, list node and page rounding of the arrays).
    static constexpr std::size_t entry_overhead = sizeof(Entry) + 2 * 64 + 2 * 4096;
public:
    class Lease {
        friend class PrefixStore;
        std::shared_ptr<Entry> entry_;
        explicit Lease(std::shared_ptr<Entry> entry) : entry_(std::move(entry)) {}
    public:
        Lease() = default;
        explicit operator bool() const { return bool(entry_); }
        const Image& image() const { return *entry_->image; }
        std::size_t tokens() const { return entry_->tokens.size(); }
    };

    explicit PrefixStore(std::size_t cap) : cap_(cap) {}
    PrefixStore(const PrefixStore&) = delete;
    PrefixStore& operator=(const PrefixStore&) = delete;

    // Includes all retained metadata. Zero means invalid or unrepresentable.
    static std::size_t retention_bytes(const PrefixScope& scope, std::size_t count, std::size_t image_bytes) {
        return retention_bytes(fields(scope), scope.generation, count, image_bytes);
    }

    bool publish(const PrefixScope& scope, std::span<const std::int32_t> tokens,
                 std::shared_ptr<const Image> image) {
        if (!image || !matches_image(*image, scope, tokens, image->bytes()) || contains(*image)) return false;
        return publish_capture(scope, tokens, image->bytes(), [&](std::size_t) { return std::move(image); });
    }

    // Reserve the entire known charge before capture starts. Capture runs
    // synchronously and cannot call back into this store. Failed capture or
    // publication does not leave a reservation behind or expose an entry.
    template <class Capture>
    bool publish_capture(const PrefixScope& scope, std::span<const std::int32_t> tokens,
                         std::size_t image_bytes, Capture&& capture) {
        const auto key = fields(scope);
        const auto charge = retention_bytes(key, scope.generation, tokens.size(), image_bytes);
        if (!charge || charge > cap_ || std::any_of(tokens.begin(), tokens.end(), [](std::int32_t id) {
                return id < 0 || id >= vocabulary_size;
            })) return false;
        for (const auto& e : entries_)
            if (e->matches(key, scope.generation, tokens)) return false;
        if (!make_room(charge)) return false;

        auto image = std::forward<Capture>(capture)(charge);
        if (!image || !matches_image(*image, scope, tokens, image_bytes) || contains(*image)) return false;

        const auto scope_bytes = charge - image_bytes - entry_overhead - tokens.size_bytes();
        entries_.push_back(std::make_shared<Entry>(key, scope.generation, tokens, scope_bytes, charge, std::move(image)));
        used_ += charge;
        return true;
    }

    // A replacement attempt must not leave the old image visible as if it
    // were freshly captured. Pinned old images still occupy the byte budget.
    void retire(const PrefixScope& scope, std::span<const std::int32_t> tokens) {
        const auto key = fields(scope);
        for (auto& e : entries_)
            if (e->matches(key, scope.generation, tokens)) e->visible = false;
        collect();
    }

    // The caller supplies the full input and its declared checkpoint cut.
    // A different segmentation is not usable, even if a shorter prefix matches.
    Lease lookup(const PrefixScope& scope, std::span<const std::int32_t> input, std::size_t cut) {
        if (!cut || cut >= input.size()) return {};
        const auto key = fields(scope);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!(*it)->matches(key, scope.generation, input.first(cut))) continue;
            (*it)->fenced = false;
            entries_.splice(entries_.end(), entries_, it);
            return Lease(*it);
        }
        return {};
    }

    // Pressure, cancellation, repository changes or uncertain state invalidate
    // reuse immediately. Storage remains charged until both fence and lease release.
    void invalidate() {
        for (auto& entry : entries_) entry->visible = false;
        collect();
    }
    // Call only after all image users' device work has actually completed.
    void fence() {
        for (auto& entry : entries_) entry->fenced = true;
        collect();
    }
    std::size_t bytes() const { return used_; }

private:
    static std::size_t retention_bytes(const Fields& key, std::uint64_t generation, std::size_t count,
                                       std::size_t image_bytes) {
        if (!generation || !count || count >= max_context || !image_bytes) return 0;
        std::size_t charge = entry_overhead + count * sizeof(std::int32_t);
        for (auto text : key) {
            if (text.empty() || text.size() > std::numeric_limits<std::size_t>::max() - charge) return 0;
            charge += text.size();
        }
        return image_bytes > std::numeric_limits<std::size_t>::max() - charge ? 0 : charge + image_bytes;
    }

    static bool matches_image(const Image& image, const PrefixScope& scope, std::span<const std::int32_t> tokens,
                              std::size_t image_bytes) {
        return image.generation() == scope.generation && image.next_position() > 0 &&
               static_cast<std::uint64_t>(image.next_position()) == tokens.size() && image.bytes() == image_bytes;
    }

    bool contains(const Image& image) const {
        return std::any_of(entries_.begin(), entries_.end(), [&](const auto& e) { return e->image.get() == &image; });
    }

    static bool reclaimable(const std::shared_ptr<Entry>& e) {
        return e->fenced && e.use_count() == 1 && e->image.use_count() == 1;
    }

    bool make_room(std::size_t charge) {
        collect();
        const auto limit = cap_ - charge;
        if (used_ <= limit) return true;

        // Don't evict usable entries for a reservation that can't fit beside
        // the pinned ones. Find the end of the minimum reclaimable LRU prefix.
        auto end = entries_.begin();
        const auto needed = used_ - limit;
        std::size_t reclaim = 0;
        for (; end != entries_.end() && reclaim < needed; ++end)
            if (reclaimable(*end)) reclaim += (*end)->charge;
        if (reclaim < needed) return false;

        for (auto it = entries_.begin(); it != end;) {
            if (reclaimable(*it)) {
                used_ -= (*it)->charge;
                it = entries_.erase(it);
            } else ++it;
        }
        return true;
    }

    void collect() {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (!(*it)->visible && reclaimable(*it)) {
                used_ -= (*it)->charge;
                it = entries_.erase(it);
            } else ++it;
        }
    }
    std::size_t cap_, used_ = 0;
    std::list<std::shared_ptr<Entry>> entries_;
};

}  // namespace infer
