// Synthetic host images only. No engine session, device, model or request data.
#include "deep256_checkpoint.hpp"
#include <strata/core/conversation_cache.hpp>
#include <strata/kernels/ngram.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <source_location>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using replay31::Checkpoint;
using replay31::Difference;
using replay31::Key;
using replay31::compare;
using Buffer = strata::core::ConversationBuffer;
using Image = strata::core::SavedConversation;
using At = std::source_location;

void require(bool ok, const char* message, At at = At::current()) {
    if (!ok) {
        std::fprintf(stderr, "checkpoint CPU control failed at line %u: %s\n", unsigned(at.line()), message);
        std::exit(EXIT_FAILURE);
    }
}

void rejects(auto operation, At at = At::current()) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    require(false, "invalid input accepted", at);
}

void native_key() {
    // Full q4_lite geometry_key and branch-B cut, without allocating native KV.
    constexpr int32_t vocab = strata::core::kCompiledGeometry.n_vocab;
    Key key{"workspace", "model", "draft", "render", "k8v4", 7, 0, 40,
            {2048, 40, 4, 128, 16, 32, 4, 8192, 4096, 16, 2, 256, 4, 128, 4, 256, 256, 512},
            std::vector<int32_t>(20'017), vocab - 1};
    std::iota(key.ids.begin(), key.ids.end(), 0);
    key.ids.back() = vocab - 1;
    replay31::validate_key(key);
    auto invalid = [&] { replay31::validate_key(key); };
    key.geometry[13] = -1;
    rejects(invalid);
    key.geometry[13] = 64;  // reduced index width is not native, even if structurally valid
    rejects(invalid);
    key.geometry[13] = 128;
    key.ids.back() = vocab;
    rejects(invalid);
    key.ids.back() = vocab - 1;
    key.draft_next = vocab;
    rejects(invalid);
    key.draft_next = -1;
    rejects(invalid);
    key.draft_next = 0;
    key.ids.resize(262'145);
    rejects(invalid);
}

// Two QSA layers (3, 7) interspersed with six small GDN states, then draft.
// Keep the compiled PLE history width; the other payloads use miniature dimensions.
Image fixture(size_t tokens = 10) {
    constexpr auto& g = strata::core::kCompiledGeometry;
    Image x;
    x.geometry = {g.n_embd, 8, 4, 2, 1, 2, 4, 8, 4, 4, 2, 64, 1, 4, g.hc, g.hc_lr, g.n_expert, g.n_ff};
    x.layer_hi = 8;
    x.cvec = true;
    auto& live = x.live;
    live.ids.resize(tokens);
    std::iota(live.ids.begin(), live.ids.end(), 1);
    live.gdn.resize(6 * (8 + 24) * sizeof(float), 0x11);
    live.ple.resize(strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float), 0x22);
    live.tails.resize(2 * 3 * 16, 0x33);
    live.dead.resize(2 * 16, 0x44);
    live.block_pos.resize(2 * sizeof(int32_t));
    const int32_t last = tokens < 4 ? 0 : int32_t((tokens / 4 - 1) * 4);
    x.kv.resize(3);
    for (size_t j = 0; j < x.kv.size(); ++j) {
        auto& kv = x.kv[j];
        const bool draft = j == 2;
        kv.format = draft ? 1 : 3;  // INT8 draft; main K8 plus Q4_0 V (scales inline)
        kv.page_size = 4;
        kv.cells = ((tokens + 3) / 4) * 4;
        kv.heads = 2;
        kv.head_dim = 64;
        kv.idx_dim = 4;
        const size_t rows = kv.cells * kv.heads;
        kv.k.resize(rows * 64, 0x51 + j);
        kv.v.resize(rows * (draft ? 64 : 36), 0x61 + j);
        kv.k_scale.resize(rows * 2, 0x31 + j);
        if (draft) {
            kv.v_scale.resize(rows * 2, 0x34);
        } else {
            kv.pooled_rows = tokens / 4 + 1;
            kv.pooled.resize(kv.pooled_rows * 16, 0x44);  // spare row matches dead
            std::memcpy(live.block_pos.data() + j * sizeof(last), &last, sizeof(last));
        }
    }
    return x;
}

Key key_for(const Image& x) {
    return {"workspace", "model", "draft", "render", "k8v4", 7,
            x.layer_lo, x.layer_hi, x.geometry, x.live.ids, 11};
}

void flip(Buffer& b, size_t i) {
    require(b.visit(i, 1, [](uint8_t* p, size_t, size_t) {
        *p ^= 1;
        return true;
    }), "mutation outside buffer");
}

void flip(std::vector<uint8_t>& b, size_t i) { b.at(i) ^= 1; }

void expect(const Image& a, const Image& b, const Difference& want, At at = At::current()) {
    const auto got = compare(a, b);
    require(got && got->component == want.component && got->layer == want.layer &&
            got->position == want.position && got->byte == want.byte, "wrong first divergence", at);
}

void mutations(const Image& saved) {
    Image x = fixture();
    auto change = [&](auto& data, size_t i, const Difference& want, At at = At::current()) {
        flip(data, i);
        expect(saved, x, want, at);
        flip(data, i);
    };
    // Last page: rows 16,17 and 20,21 are live, with two holes after each head.
    auto& main = x.kv[1];
    auto& draft = x.kv[2];
    change(main.k, 21 * 64 + 63, {"k", 7, 9, 127});
    change(main.v, 21 * 36 + 35, {"v", 7, 9, 71});
    change(main.v, 21 * 36 + 18, {"v", 7, 9, 54});  // second Q4_0 block's scale
    change(main.k_scale, 21 * 2 + 1, {"k_scale", 7, 9, 3});
    change(main.pooled, 16 + 7, {"pooled", 7, 4, 7});
    change(main.pooled, 32 + 3, {"pooled", 7, 8, 3});
    change(x.live.tails, 48 + 16 + 13, {"tail", 7, 9, 13});
    change(x.live.dead, 16 + 5, {"dead", 7, 0, 5});
    change(x.live.block_pos, 4 + 1, {"block_pos", 7, 4, 1});
    change(x.live.gdn, 3 * 128 + 31, {"gdn", 4, 10, 31});
    change(x.live.gdn, 5 * 128 + 127, {"conv", 6, 10, 95});
    change(x.live.ple, x.live.ple.size() - 1, {"ple", -1, 10, x.live.ple.size() - 1});
    change(draft.k, 21 * 64 + 7, {"draft_k", 8, 9, 71});
    change(draft.v, 21 * 64 + 9, {"draft_v", 8, 9, 73});
    change(draft.k_scale, 21 * 2, {"draft_k_scale", 8, 9, 2});
    change(draft.v_scale, 21 * 2 + 1, {"draft_v_scale", 8, 9, 3});

    flip(main.k, 18 * 64);
    flip(main.v, 22 * 36);
    flip(main.k_scale, 19 * 2);
    flip(draft.k, 23 * 64);
    flip(draft.v, 18 * 64);
    flip(draft.v_scale, 22 * 2);
    flip(x.live.tails, 48 + 32);
    require(!compare(saved, x), "unused cells or tail compared");
    // The earlier token is physically later: page 1, head 1 vs. head 0.
    flip(x.kv[0].k, 9 * 64);
    flip(x.kv[0].k, 12 * 64 + 5);
    expect(saved, x, {"k", 3, 4, 69});
}

void block_boundaries() {
    const auto full = fixture(8);
    auto x = full;
    flip(x.live.tails, 0);
    require(!compare(full, x), "stale tail at completed block");
    flip(x.kv[0].pooled, 32);
    expect(full, x, {"pooled", 3, 8, 0});
    const auto partial = fixture(3);
    x = partial;
    flip(x.live.block_pos, 0);
    require(!compare(partial, x), "unwritten block position compared");
    flip(x.live.tails, 47);
    expect(partial, x, {"tail", 3, 2, 15});
}

void dirty_destination(const Image& saved) {
    auto dest = fixture();
    auto& k = dest.kv[1].k;
    const auto& src = saved.kv[1].k;
    // Poison this entire component. Force a segment break inside a live row.
    constexpr uint8_t poison = 0xa5;
    k.resize(0);
    k.resize(20 * 64 + 13, poison);
    k.resize(src.size(), poison);
    auto copy = [&](size_t at, size_t count) {
        require(k.visit(at, count, [&](uint8_t* p, size_t n, size_t offset) {
            return src.read(p, offset, n);
        }), "CPU range copy failed");
    };
    // Use the two invalid runs as canaries around the last head's live rows.
    auto guards = [&] {
        for (size_t start : {18 * 64, 22 * 64})
            if (!k.visit(start, 2 * 64, [](const uint8_t* p, size_t n, size_t) {
                return std::all_of(p, p + n, [](uint8_t b) { return b == poison; });
            })) return false;
        return true;
    };
    expect(saved, dest, {"k", 7, 0, 0});  // skipped
    copy(0, 18 * 64);
    copy(20 * 64, 2 * 64 - 1);
    expect(saved, dest, {"k", 7, 9, 127});  // short by one byte
    copy(22 * 64 - 1, 1);
    require(!compare(saved, dest) && guards(), "clean overwrite or guard check failed");
    copy(22 * 64, 1);  // deliberately overrun into padding: logical equality is not a guard
    require(!compare(saved, dest) && !guards(), "overrun escaped independent guard");
}

void invalid_images(const Image& saved) {
    auto malformed = [&](auto corrupt, At at = At::current()) {
        auto bad = fixture();
        corrupt(bad);
        rejects([&] { (void)compare(saved, bad); }, at);
        rejects([&] { (void)compare(bad, saved); }, at);
        const Key key = key_for(bad);  // a matching key must not certify broken storage
        rejects([&] { (void)Checkpoint(key, std::move(bad), SIZE_MAX); }, at);
    };
    malformed([](Image& x) { x.live.ids[1] = -1; });
    malformed([](Image& x) { x.layer_lo = 1; });
    malformed([](Image& x) { --x.layer_hi; });
    malformed([](Image& x) { x.geometry[2] = 0; });
    // A wrapping recurrence product would give the original byte count.
    malformed([](Image& x) { x.geometry[3] += int64_t{1} << 61; });
    malformed([](Image& x) { x.geometry[13] = INT64_MAX; });
    malformed([](Image& x) { x.kv[0].format = 1; });
    malformed([](Image& x) { x.kv[1].page_size = 8; });
    malformed([](Image& x) { x.kv[0].cells = 10; });
    malformed([](Image& x) { x.kv[0].k.pop_back(); });  // even missing padding truncates storage
    malformed([](Image& x) { x.kv[0].v.resize(0); });
    malformed([](Image& x) { x.kv[1].k_scale.resize(0); });
    malformed([](Image& x) { x.kv[1].v_scale.resize(1); });
    malformed([](Image& x) { x.kv[1].pooled.pop_back(); });
    malformed([](Image& x) { x.kv.pop_back(); });
    malformed([](Image& x) { x.live.gdn.front() ^= 1; x.kv.back().v_scale.pop_back(); });
    malformed([](Image& x) { x.live.gdn.pop_back(); });
    malformed([](Image& x) { x.live.ple.clear(); });
    malformed([](Image& x) { x.live.tails.pop_back(); });
    malformed([](Image& x) { x.live.dead.clear(); });
    malformed([](Image& x) { x.live.block_pos.clear(); });
    malformed([](Image& x) { x.cvec = false; });
    malformed([](Image& x) { x.live.imgs.emplace_back(); });
    malformed([](Image& x) { x.checkpoints.emplace_back(); });
    malformed([](Image& x) { x.live.stage_parts.emplace_back(); });
    malformed([](Image& x) { x.stage_images.emplace_back(); });
    malformed([](Image& x) { x.live.dev_tag = 1; });
    malformed([](Image& x) { x.kv.back().dev_tag = 1; });
    malformed([](Image& x) { x.pending = std::make_shared<int>(); });
    malformed([](Image& x) { x.live_pending = std::make_shared<int>(); });
    malformed([](Image& x) { x.kv[0].pending = std::make_shared<int>(); });
}

void run() {
    native_key();
    auto image = fixture();
    const Key key = key_for(image);
    const size_t bytes = image.bytes();
    rejects([&] { (void)Checkpoint(key, std::move(image), bytes - 1); });
    auto bad_key = [&](auto edit, At at = At::current()) {
        auto other = key;
        edit(other);
        rejects([&] { (void)Checkpoint(other, std::move(image), bytes); }, at);
    };
    bad_key([](Key& k) { k.owner.clear(); });
    bad_key([](Key& k) { k.layout = "q8"; });
    bad_key([](Key& k) { k.generation = 0; });
    bad_key([](Key& k) { k.draft_next = -1; });
    bad_key([](Key& k) { ++k.ids[2]; });
    bad_key([](Key& k) { ++k.geometry[17]; });
    bad_key([](Key& k) { ++k.layer_lo; });
    require(!compare(image, fixture()), "failed admission consumed the source");
    const Checkpoint checkpoint(key, std::move(image), bytes);
    rejects([&] { (void)checkpoint.get(key, bytes - 1); });
    auto miss = [&](auto edit, At at = At::current()) {
        auto other = key;
        edit(other);
        rejects([&] { (void)checkpoint.get(other, bytes); }, at);
    };
    miss([](Key& k) { k.owner += "2"; });
    miss([](Key& k) { k.model += "2"; });
    miss([](Key& k) { k.draft += "2"; });
    miss([](Key& k) { k.render += "2"; });
    miss([](Key& k) { k.layout = "q8"; });
    miss([](Key& k) { ++k.generation; });
    miss([](Key& k) { ++k.layer_lo; });
    miss([](Key& k) { --k.layer_hi; });
    miss([](Key& k) { ++k.geometry[17]; });
    miss([](Key& k) { ++k.ids[2]; });
    miss([](Key& k) { k.ids.pop_back(); });
    miss([](Key& k) { ++k.draft_next; });  // same prefix, different MTP lookahead
    miss([](Key& k) { k.draft_next = -1; });

    const auto& saved = checkpoint.get(key, bytes);
    auto other = fixture();
    ++other.live.ids[2];
    rejects([&] { (void)compare(saved, other); });
    other = fixture();
    flip(other.kv[0].pooled, 32);
    rejects([&] { (void)Checkpoint(key, std::move(other), SIZE_MAX); });
    other = fixture();
    flip(other.live.block_pos, 0);
    rejects([&] { (void)Checkpoint(key, std::move(other), SIZE_MAX); });
    mutations(saved);
    block_boundaries();
    dirty_destination(saved);
    invalid_images(saved);
    require(!compare(checkpoint.get(key, bytes), fixture()), "saved state changed");
}
}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception&) {
        std::fputs("checkpoint CPU control failed: unexpected exception\n", stderr);
        return EXIT_FAILURE;
    }
    std::puts("checkpoint CPU controls passed");
    return EXIT_SUCCESS;
}
