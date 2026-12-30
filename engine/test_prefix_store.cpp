#include "prefix_store.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

using namespace infer;
void require(bool ok) { if (!ok) throw std::runtime_error("prefix store test failed"); }
struct Image {
    std::uint64_t gen;
    std::int64_t pos;
    std::size_t size;
    std::uint64_t generation() const { return gen; }
    std::int64_t next_position() const { return pos; }
    std::size_t bytes() const { return size; }
};
std::shared_ptr<const Image> image(std::int64_t pos, std::size_t size = 4, std::uint64_t gen = 1) {
    return std::make_shared<const Image>(Image{gen, pos, size});
}
int main() {
    using Store = PrefixStore<Image>;
    PrefixScope a{"owner", "workspace", "revision", "model", "config", "render", "kv", "a", 1};
    auto b = a; b.branch = "b";
    const std::array<std::int32_t, 1> first{1};
    const std::array<std::int32_t, 2> ab{1, 2}, ac{1, 3};
    const std::array<std::int32_t, 3> abc{1, 2, 4}, acd{1, 3, 4};
    const auto charge = Store::retention_bytes(a, ab.size(), 4);
    const auto short_charge = Store::retention_bytes(a, first.size(), 4);
    require(charge > 4 && short_charge < charge);

    Store store(2 * charge);
    require(!store.lookup(a, abc, 2));
    require(store.publish(a, ab, image(2)));
    require(store.publish(b, ac, image(2)));
    { auto lease = store.lookup(a, abc, 2); require(lease && lease.tokens() == 2 && lease.image().bytes() == 4); }
    { auto lease = store.lookup(b, acd, 2); require(bool(lease)); }
    { auto lease = store.lookup(a, abc, 2); require(bool(lease)); } // resume A
    require(!store.lookup(a, acd, 2) && !store.lookup(b, abc, 2) && !store.lookup(a, ab, 2));
    auto changed = a; changed.revision = "other";
    require(!store.lookup(changed, abc, 2));
    changed = a; changed.owner = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; changed.workspace = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; changed.model = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; changed.config = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; changed.render = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; changed.kv_layout = "other"; require(!store.lookup(changed, abc, 2));
    changed = a; ++changed.generation; require(!store.lookup(changed, abc, 2));
    require(!store.publish(a, ab, image(2)));
    require(!store.publish(a, ac, image(1)) && !store.publish(a, ac, image(2, 4, 2)));
    require(!store.publish(a, ac, image(2, 2 * charge))); // own metadata also needs room
    require(!store.publish(a, ac, image(2))); // both unfenced
    store.fence();
    require(store.publish(a, ac, image(2))); // LRU B evicted, A retained
    require(!store.lookup(b, acd, 2));
    auto lease = store.lookup(a, abc, 2);
    store.invalidate();
    require(!store.lookup(a, abc, 2) && store.bytes() == charge);
    const auto cap_filling_image = charge + 4;
    require(!store.publish(b, ab, image(2, cap_filling_image))); // active lease cannot be evicted
    store.fence();
    require(!store.publish(b, ab, image(2, cap_filling_image))); // still leased
    lease = {};
    require(store.publish(b, ab, image(2, cap_filling_image)) && store.bytes() == 2 * charge);

    Store segments(charge + short_charge);
    require(segments.publish(a, first, image(1)));
    require(!segments.lookup(a, abc, 2)); // exact cut missing despite the shorter image
    require(segments.publish(a, ab, image(2)));
    require(!segments.lookup(a, abc, 0) && !segments.lookup(a, abc, 3) && !segments.lookup(a, abc, 4));
    require(!segments.lookup(a, acd, 2)); // matching short image is not a fallback
    { auto exact = segments.lookup(a, abc, 1); require(exact && exact.tokens() == 1); }

    auto held = image(2, 4);
    Store external(charge);
    require(external.publish(a, ab, held));
    external.retire(a, ab);
    require(!external.lookup(a, abc, 2) && external.bytes() == charge);
    bool started = false;
    require(!external.publish_capture(a, ab, 4, [&](std::size_t) {
        started = true;
        return image(2);
    }) && !started); // a retired but externally held image still occupies the cap
    held.reset();
    require(!external.publish_capture(a, ab, 4, [&](std::size_t) {
        started = true;
        return std::shared_ptr<const Image>{};
    }) && started);
    require(!external.lookup(a, abc, 2) && external.bytes() == 0);
    require(!external.publish_capture(a, ab, 4, [&](std::size_t) {
        return image(2, 3); // capture must agree with the exact reservation
    }) && external.bytes() == 0);
    require(external.publish(a, ab, image(2)));

    // The prospective image is charged with this prefix's actual metadata,
    // not the whole cache. Leave room for another image even when it is leased.
    Store bounded(charge + short_charge);
    require(bounded.publish(a, ab, image(2)));
    auto pinned = bounded.lookup(a, abc, 2);
    require(bounded.publish_capture(b, first, 4, [&](std::size_t total) {
        require(total == short_charge);
        return image(1);
    }));
    require(bounded.bytes() == charge + short_charge);
    require(!bounded.publish(b, ac, image(2))); // metadata puts it over the cap beside A
    require(bounded.bytes() == charge + short_charge); // an impossible reservation evicts nothing
    pinned = {};
    bounded.invalidate(); // incomplete users stay charged even after releasing a lease
    require(bounded.bytes() == charge);
    bounded.fence();
    require(bounded.bytes() == 0);

    auto long_scope = a;
    long_scope.revision.append(4096, 'x');
    const auto long_charge = Store::retention_bytes(long_scope, ab.size(), 4);
    require(long_charge == charge + 4096);
    Store too_small(long_charge - 1);
    require(!too_small.publish(long_scope, ab, image(2)) && too_small.bytes() == 0);
    require(Store::retention_bytes(a, ab.size(), std::numeric_limits<std::size_t>::max()) == 0);
    auto scratch_scope = long_scope;
    auto scratch_tokens = ab;
    Store owned(long_charge);
    require(owned.publish(scratch_scope, scratch_tokens, image(2)));
    scratch_scope.revision.clear();
    scratch_tokens[1] = 3;
    { auto saved = owned.lookup(long_scope, abc, 2); require(bool(saved)); }
    require(!owned.lookup(scratch_scope, acd, 2));

    Store invalid(charge);
    changed = a; changed.owner.clear();
    require(!invalid.publish(changed, ab, image(2)));
    changed = a; changed.generation = 0;
    require(!invalid.publish(changed, ab, image(2, 4, 0)));
    const std::array<std::int32_t, 2> negative{1, -1}, out_of_vocab{1, vocabulary_size};
    require(!invalid.publish(a, negative, image(2)) && !invalid.publish(a, out_of_vocab, image(2)));
    require(invalid.bytes() == 0);
}
