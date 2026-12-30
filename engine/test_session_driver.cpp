#include "session_driver.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infer;
using Token = std::int32_t;
using Tokens = std::span<const Token>;

void require(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("session driver test failed at line " + std::to_string(at.line()));
}

template <class F>
void rejects(F f, std::string_view message, std::source_location at = std::source_location::current()) {
    try { f(); }
    catch (const std::runtime_error& error) { require(error.what() == message, at); return; }
    require(false, at);
}

struct Window {
    std::int64_t position;
    std::size_t width;
    bool operator==(const Window&) const = default;
};

// A CPU token state machine. Picks depend on the full ordered state, and an
// operation cannot read/copy that state until its enqueued work is fenced.
struct TokenBackend {
    enum class Fault { none, cancel_window, wrong_width, missing_pick };
    enum class FenceFault { none, before_reset, outstanding };
    std::vector<Token> state;
    std::vector<Window> windows;
    int resets = 0;
    bool fenced = false;
    Fault fault = Fault::none;
    FenceFault fence_fault = FenceFault::none;
    std::size_t fault_at = 0, cancel_fence_at = 0;

    void wait() {
        if (state.size() == cancel_fence_at &&
            (fenced ? fence_fault == FenceFault::before_reset : fence_fault == FenceFault::outstanding))
            throw std::runtime_error("cancelled fence");
        fenced = true;
    }
    void reset() {
        require(fenced);
        ++resets;
        state.clear();
        fenced = false;
    }
    std::size_t run_first(Tokens tokens, std::int64_t absolute, std::span<Token> out, FirstProfile& profile) {
        ++profile.windows;
        ++profile.widths[tokens.size() - 1];
        return run(tokens, absolute, out);
    }
    std::size_t run(Tokens tokens, std::int64_t absolute, std::span<Token> out) {
        require(absolute == static_cast<std::int64_t>(state.size()) && tokens.size() == out.size());
        require(!tokens.empty() && tokens.size() <= 8);
        windows.push_back({absolute, tokens.size()});
        fenced = false;
        std::uint32_t digest = 0;
        for (auto id : state) digest = 33u * digest + static_cast<std::uint32_t>(id);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto id = tokens[i];
            state.push_back(id);
            digest = 33u * digest + static_cast<std::uint32_t>(id);
            out[i] = id == 20 ? 9001 : id == 9001 ? 9002 : id == 9002 ? end_of_turn : 10000 + digest % 4093;
        }
        if (windows.size() == fault_at) {
            if (fault == Fault::cancel_window) throw std::runtime_error("cancelled window");
            if (fault == Fault::wrong_width) return tokens.size() - 1;
            if (fault == Fault::missing_pick) out.back() = -1;
        }
        return tokens.size();
    }
};

struct TokenImage {
    std::vector<Token> prefix;
    std::uint64_t stamp;
    std::size_t device_charge;
    std::uint64_t generation() const { return stamp; }
    std::int64_t next_position() const { return static_cast<std::int64_t>(prefix.size()); }
    std::size_t bytes() const { return std::span(prefix).size_bytes() + device_charge; }
};

struct TokenCache {
    enum class Restore { normal, pressure, dirty_failure };
    static constexpr std::size_t gdn_payload = 64, gdn_allocation = 84;
    TokenBackend& backend;
    PrefixStore<TokenImage> store;
    const std::size_t device_charge;
    Restore restore_mode = Restore::normal;
    bool late_capture_rejection = false, fail_capture = false;
    int invalidations = 0;
    std::size_t copied = 0, d2d = 0, status = 0;

    TokenCache(TokenBackend& b, std::size_t cap, bool device)
        : backend(b), store(cap), device_charge(device ? gdn_allocation : 0) {}

    bool capture(const PrefixScope& scope, Tokens prefix) {
        require(backend.fenced && std::ranges::equal(backend.state, prefix));
        copied = d2d = status = 0;
        store.retire(scope, prefix);
        const bool kept = store.publish_capture(scope, prefix, prefix.size_bytes() + device_charge,
            [&](std::size_t) -> std::shared_ptr<const TokenImage> {
                if (fail_capture) throw std::runtime_error("interrupted capture");
                auto image = std::make_shared<TokenImage>(backend.state, scope.generation, device_charge);
                copied = prefix.size_bytes();
                if (device_charge) {
                    d2d = gdn_payload;
                    status = 4;
                }
                if (late_capture_rejection) return {};
                return image;
            });
        if (!kept) store.invalidate();
        return kept;
    }

    bool restore(const PrefixScope& scope, Tokens full, std::size_t cut) {
        require(backend.fenced && backend.state.empty());
        copied = d2d = status = 0;
        auto image = store.lookup(scope, full, cut);
        if (!image) return false;
        if (restore_mode == Restore::pressure) {
            image = {};
            store.fence();
            store.invalidate();
            return false;
        }
        backend.state = image.image().prefix;
        if (restore_mode == Restore::dirty_failure) {
            backend.state.back() = 0;
            throw std::runtime_error("dirty restore");
        }
        // Model the full destination readback as well as the copy into it.
        require(std::ranges::equal(backend.state, image.image().prefix));
        copied = std::span(image.image().prefix).size_bytes() + std::span(backend.state).size_bytes();
        if (device_charge) {
            d2d = gdn_payload;
            status = 8;
        }
        image = {};
        store.fence();
        return true;
    }

    void invalidate() {
        ++invalidations;
        store.invalidate();
        copied = d2d = status = 0;
    }
    std::size_t bytes() const { return store.bytes(); }
    std::size_t transferred() const { return copied; }
    std::size_t gdn_device_bytes() const { return bytes() ? device_charge : 0; }
    std::size_t gdn_d2d_bytes() const { return d2d; }
    std::size_t gdn_status_bytes() const { return status; }
};

Config config(int context, SessionGdn mode) {
    Config cfg;
    cfg.context = context;
    cfg.session_gdn = mode;
    return cfg;
}

struct Harness {
    TokenBackend backend;
    TokenCache cache;
    SessionDriver driver;

    explicit Harness(int context = max_context, std::size_t cap = 1u << 20, SessionGdn mode = SessionGdn::off)
        : cache(backend, cap, mode == SessionGdn::device), driver(config(context, mode)) {}

    SessionResult run(const SessionRequest& request, Tokens ids) {
        auto result = driver.run(request, ids, backend, cache);
        require(backend.fenced && result.committed == static_cast<std::int64_t>(backend.state.size()));
        require(result.first_ns > 0 && result.first_ns <= result.elapsed_ns);
        require(result.capture_ns >= 0 && result.restore_ns >= 0 &&
                result.capture_ns + result.restore_ns <= result.first_ns);
        return result;
    }
};

SessionRequest request(SessionOp op, int cut = 0, int cap = 4) {
    return {op, "owner", "workspace", "revision", "arithmetic", "private-A", "unused", 1, cut, cap};
}

std::vector<Token> prompt(std::size_t count) {
    std::vector<Token> result(count);
    std::iota(result.begin(), result.end(), 100);
    result.back() = 20;
    return result;
}

void equivalent(const SessionResult& a, const SessionResult& b) {
    require(a.completion.ids == b.completion.ids && a.completion.finish_reason == b.completion.finish_reason &&
            a.completion.stop_id == b.completion.stop_id && a.committed == b.committed && a.pending == b.pending);
}

void ordinal_matrix(SessionGdn mode) {
    constexpr std::array cold_ops{SessionOp::split, SessionOp::split, SessionOp::split, SessionOp::split,
        SessionOp::split, SessionOp::reset, SessionOp::replay, SessionOp::reset, SessionOp::replay,
        SessionOp::split, SessionOp::split, SessionOp::split, SessionOp::reset};
    constexpr std::array other_ops{SessionOp::restore, SessionOp::reuse, SessionOp::reuse, SessionOp::reuse,
        SessionOp::reuse, SessionOp::reset, SessionOp::append, SessionOp::reset, SessionOp::append,
        SessionOp::reuse, SessionOp::save, SessionOp::reuse, SessionOp::reset};
    constexpr std::array cuts{8, 8, 8, 8, 8, 0, 0, 0, 0, 8, 960, 960, 0};
    constexpr std::array<Token, 3> raw{30, 31, 32};
    auto arithmetic = prompt(19), repair = prompt(1036), marker = arithmetic;
    marker[8] = 900;
    Harness cold(max_context, 1u << 20, mode), other(max_context, 1u << 20, mode);
    const bool timed = mode != SessionGdn::off, device = mode == SessionGdn::device;
    std::size_t held = 0;
    for (std::size_t i = 0; i < cold_ops.size(); ++i) {
        const bool continuation = i == 6 || i == 8;
        auto row = request(cold_ops[i], cuts[i], continuation ? 8 : i == 7 ? 1 : 4);
        Tokens ids = arithmetic;
        if (continuation) ids = raw;
        if (i == 2) { row.share = "marker"; row.branch = "private-B"; ids = marker; }
        if (i == 4) row.revision = "updated";
        if (i == 10 || i == 11) { row.share = "repair"; ids = repair; }
        const auto a = cold.run(row, ids);
        row.op = other_ops[i];
        const auto b = other.run(row, ids);
        equivalent(a, b);
        require(cold.backend.state == other.backend.state);
        require(!a.reused && !a.captured_bytes && !a.restored_bytes && !a.cache_bytes);
        require(!a.capture_ns && !a.restore_ns && !a.gdn_device_bytes && !a.gdn_d2d_bytes && !a.gdn_status_bytes);
        const auto prefix_bytes = static_cast<std::size_t>(cuts[i]) * sizeof(Token);
        const bool hit = i == 0 || i == 1 || i == 3 || i == 11;
        const bool capture = i == 0 || i == 10;
        require(b.reused == (hit ? static_cast<std::size_t>(cuts[i]) : 0));
        require(b.restored_bytes == (hit ? 2 * prefix_bytes : 0));
        require(b.captured_bytes == (capture ? prefix_bytes : 0));
        require((b.capture_ns > 0) == (timed && capture));
        require((b.restore_ns > 0) == (timed && (i == 0 || row.op == SessionOp::reuse)));
        require(b.gdn_d2d_bytes == (device ? (capture + hit) * TokenCache::gdn_payload : 0));
        require(b.gdn_status_bytes == (device ? (capture ? 4u : 0u) + (hit ? 8u : 0u) : 0));
        if (capture) {
            require(b.cache_bytes > prefix_bytes + (device ? TokenCache::gdn_allocation : 0));
            held = b.cache_bytes;
        }
        if (i == 5 || i == 12) held = 0;
        require(b.cache_bytes == held);
        require(b.gdn_device_bytes == (device && held ? TokenCache::gdn_allocation : 0));
        if (i == 5) require(b.completion.stop_id == end_of_turn && b.pending == -1 && b.committed == 21);
        if (i == 6) require(b.committed == 31 && b.completion.ids.size() == 8);
        if (i == 7) require(b.pending == 9001 && b.committed == 19);
        if (i == 8) require(b.committed == 30 && b.completion.ids.size() == 8);
    }
}

void segments_and_shared_cut() {
    auto ids = prompt(23);
    Harness h;
    const auto row = request(SessionOp::restore, 9, 1);
    const auto saved = h.run(row, ids);
    const std::vector<Window> split{{0, 8}, {8, 1}, {9, 8}, {17, 6}};
    require(h.backend.windows == split && h.backend.resets == 2 && saved.reused == 9);

    Harness independent;
    auto cold = row;
    cold.op = SessionOp::split;
    auto reuse = row;
    reuse.op = SessionOp::reuse;
    reuse.branch = "shared-private-B";
    ids[9] = 900; // permitted shared cut, but independent suffix
    ids.back() = 901;
    h.backend.windows.clear();
    equivalent(independent.run(cold, ids), h.run(reuse, ids));
    require(h.backend.windows == std::vector<Window>{{9, 8}, {17, 6}});
    require(h.backend.state == ids);

    h.backend.windows.clear();
    ids[0] = 902;
    const auto edited = h.run(reuse, ids);
    require(!edited.reused && edited.cache_bytes == saved.cache_bytes && h.backend.windows == split);
    require(h.backend.state == ids);
    ids[0] = 100;
    reuse.cut = 8; // even an exact shorter prefix is not this image's checkpoint
    h.backend.windows.clear();
    require(!h.run(reuse, ids).reused);
    require(h.backend.windows == std::vector<Window>{{0, 8}, {8, 8}, {16, 7}});
}

void replay_and_continuation() {
    const auto ids = prompt(17);
    constexpr std::array<Token, 2> raw{40, 41};
    for (const int cap : {1, 4}) {
        Harness a, b;
        const auto reset = request(SessionOp::reset, 0, cap);
        a.run(reset, ids);
        b.run(reset, ids);
        a.backend.windows.clear();
        b.backend.windows.clear();
        const auto replay = a.run(request(SessionOp::replay, 0, 1), raw);
        const auto append = b.run(request(SessionOp::append, 0, 1), raw);
        equivalent(replay, append);
        require(a.backend.state == b.backend.state);
        auto expected = ids;
        expected.push_back(9001);
        if (cap != 1) expected.push_back(9002);
        expected.insert(expected.end(), raw.begin(), raw.end());
        require(a.backend.state == expected);
        if (cap == 1) {
            require(a.backend.windows == std::vector<Window>{{0, 8}, {8, 8}, {16, 1}, {17, 3}});
            require(b.backend.windows == std::vector<Window>{{17, 3}});
        } else {
            require(a.backend.windows == std::vector<Window>{{0, 8}, {8, 8}, {16, 1}, {17, 1}, {18, 1}, {19, 2}});
            require(b.backend.windows == std::vector<Window>{{19, 2}});
        }
        constexpr std::string_view mismatch = "session continuation does not match the previous private branch";
        rejects([&] { a.run(request(SessionOp::replay), raw); }, mismatch);
    }

    for (auto name : {&SessionRequest::owner, &SessionRequest::workspace, &SessionRequest::revision,
                      &SessionRequest::share, &SessionRequest::branch}) {
        Harness h;
        const auto saved = h.run(request(SessionOp::save, 8), ids);
        require(saved.cache_bytes > 0);
        auto append = request(SessionOp::append);
        append.*name = "other";
        const auto windows = h.backend.windows;
        rejects([&] { h.run(append, raw); }, "session continuation does not match the previous private branch");
        require(h.backend.windows == windows && h.cache.bytes() == 0);
    }
    Harness changed_generation;
    changed_generation.run(request(SessionOp::reset), ids);
    auto replay = request(SessionOp::replay);
    ++replay.generation;
    rejects([&] { changed_generation.run(replay, raw); }, "session continuation does not match the previous private branch");
}

void pressure_fallbacks() {
    const auto ids = prompt(23);
    Harness stock, too_small(max_context, 1, SessionGdn::host), late, restore(max_context, 1u << 20, SessionGdn::host);
    const auto row = request(SessionOp::restore, 9, 1);
    const auto cold = stock.run(request(SessionOp::split, 9, 1), ids);
    const auto rejected = too_small.run(row, ids);
    equivalent(cold, rejected);
    require(!rejected.reused && !rejected.captured_bytes && !rejected.restored_bytes && !rejected.cache_bytes);
    require(rejected.capture_ns > 0 && !rejected.restore_ns);
    require(too_small.backend.windows == stock.backend.windows && too_small.backend.resets == 1);

    late.cache.late_capture_rejection = true;
    const auto late_rejection = late.run(row, ids);
    equivalent(cold, late_rejection);
    require(!late_rejection.reused && late_rejection.captured_bytes == 9 * sizeof(Token) &&
            !late_rejection.restored_bytes && !late_rejection.cache_bytes);
    require(late.backend.windows == stock.backend.windows && late.backend.resets == 1);

    restore.cache.restore_mode = TokenCache::Restore::pressure;
    const auto missed = restore.run(row, ids);
    equivalent(cold, missed);
    require(!missed.reused && missed.captured_bytes == 9 * sizeof(Token) && !missed.restored_bytes && !missed.cache_bytes);
    require(missed.capture_ns > 0 && missed.restore_ns > 0);
    require(restore.backend.windows == std::vector<Window>{{0, 8}, {8, 1}, {0, 8}, {8, 1}, {9, 8}, {17, 6}});
    require(restore.backend.state == stock.backend.state && restore.backend.resets == 2);
}

void failures_never_publish() {
    const auto ids = prompt(23);
    const auto save = request(SessionOp::save, 9, 1);
    const auto reuse = request(SessionOp::reuse, 9, 1);
    constexpr std::string_view poisoned = "session cannot be reused after inference failure";
    const auto must_stay_failed = [&](Harness& h) {
        const auto windows = h.backend.windows;
        const auto resets = h.backend.resets;
        const auto bytes = h.cache.bytes();
        constexpr std::array<Token, 1> raw{30};
        rejects([&] { h.run(request(SessionOp::append), raw); }, poisoned);
        rejects([&] { h.run(request(SessionOp::reset), ids); }, poisoned);
        require(h.backend.windows == windows && h.backend.resets == resets && h.cache.bytes() == bytes);
    };
    for (const auto fault : {TokenBackend::Fault::wrong_width, TokenBackend::Fault::missing_pick}) {
        Harness first;
        first.backend.fault = fault;
        first.backend.fault_at = 1;
        rejects([&] { first.run(save, ids); }, fault == TokenBackend::Fault::wrong_width ?
            "verifier enqueued the wrong window width" : "missing or out-of-vocabulary verifier pick");
        require(first.backend.windows == std::vector<Window>{{0, 8}} && !first.cache.bytes());
        must_stay_failed(first);
    }

    Harness prefix;
    prefix.backend.fault = TokenBackend::Fault::cancel_window;
    prefix.backend.fault_at = 2;
    rejects([&] { prefix.run(save, ids); }, "cancelled window");
    require(prefix.backend.windows == std::vector<Window>{{0, 8}, {8, 1}} && !prefix.cache.bytes());
    must_stay_failed(prefix);

    Harness transfer;
    transfer.cache.fail_capture = true;
    rejects([&] { transfer.run(save, ids); }, "interrupted capture");
    require(transfer.backend.windows == std::vector<Window>{{0, 8}, {8, 1}} && !transfer.cache.bytes());
    must_stay_failed(transfer);

    Harness dirty;
    const auto saved_bytes = dirty.run(save, ids).cache_bytes;
    require(saved_bytes > 0);
    dirty.backend.windows.clear();
    dirty.cache.restore_mode = TokenCache::Restore::dirty_failure;
    rejects([&] { dirty.run(reuse, ids); }, "dirty restore");
    require(dirty.backend.windows.empty() && dirty.backend.state.size() == 9 && dirty.backend.state.back() == 0);
    require(dirty.cache.invalidations == 1 && dirty.cache.bytes() == saved_bytes);
    must_stay_failed(dirty);
    // Complete the transfer: only a retired entry can be collected here.
    dirty.cache.store.fence();
    require(!dirty.cache.bytes());

    auto changed = ids;
    changed[9] = 900;

    Harness final_fence;
    require(final_fence.run(save, ids).cache_bytes > 0);
    final_fence.backend.windows.clear();
    const auto final_resets = final_fence.backend.resets;
    final_fence.backend.cancel_fence_at = ids.size();
    final_fence.backend.fence_fault = TokenBackend::FenceFault::outstanding;
    rejects([&] { final_fence.run(reuse, changed); }, "cancelled fence");
    require(final_fence.backend.windows == std::vector<Window>{{9, 8}, {17, 6}});
    require(final_fence.backend.resets == final_resets + 1 && final_fence.backend.state == changed);
    require(!final_fence.backend.fenced && final_fence.cache.invalidations == 1 && !final_fence.cache.bytes());
    must_stay_failed(final_fence);

    Harness before_reset;
    require(before_reset.run(save, ids).cache_bytes > 0);
    before_reset.backend.windows.clear();
    const auto prior_resets = before_reset.backend.resets;
    before_reset.backend.cancel_fence_at = ids.size();
    before_reset.backend.fence_fault = TokenBackend::FenceFault::before_reset;
    rejects([&] { before_reset.run(reuse, changed); }, "cancelled fence");
    require(before_reset.backend.windows.empty() && before_reset.backend.resets == prior_resets);
    require(before_reset.backend.fenced && before_reset.backend.state == ids);
    require(before_reset.cache.invalidations == 1 && !before_reset.cache.bytes());
    must_stay_failed(before_reset);
}

void first_profile_boundaries() {
    auto cfg = config(max_context, SessionGdn::host);
    cfg.session_first = true;
    cfg.expert_slots = 8192;
    TokenBackend backend;
    TokenCache cache(backend, 1u << 20, false);
    SessionDriver driver(cfg);
    const auto ids = prompt(19);
    const auto saved = driver.run(request(SessionOp::save, 9), ids, backend, cache);
    require(saved.first.slots == 8192 && saved.first.windows == 4 && saved.first.wait_calls == 2);
    require(saved.first.widths[7] == 2 && saved.first.widths[0] == 1 && saved.first.widths[1] == 1);
    const auto reused = driver.run(request(SessionOp::reuse, 9), ids, backend, cache);
    require(reused.reused == 9 && reused.first.windows == 2 && reused.first.wait_calls == 2);
    require(reused.first.widths[7] == 1 && reused.first.widths[1] == 1);
    auto changed = request(SessionOp::reuse, 9);
    changed.revision = "other";
    const auto missed = driver.run(changed, ids, backend, cache);
    require(!missed.reused && missed.first.windows == 4 && missed.first.wait_calls == 2);
    const auto reset = driver.run(request(SessionOp::reset), ids, backend, cache);
    require(reset.first.windows == 3 && reset.first.wait_calls == 1);
    require(reset.first.widths[7] == 2 && reset.first.widths[2] == 1);
    rejects([&] { driver.run(request(SessionOp::split, 9), ids, backend, cache); },
            "unsupported first-token session operation");
}

void context_and_validation() {
    constexpr std::array<Token, 5> ids{50, 51, 52, 53, 54};
    constexpr std::array<Token, 2> raw{61, 62};
    Harness h(14);
    const auto first = h.run(request(SessionOp::reset, 0, 1), ids);
    require(first.pending == first.completion.ids.back() && h.backend.state.size() == 5);
    const auto last = h.run(request(SessionOp::append, 0, 8), raw);
    require(last.committed == 13 && last.pending == last.completion.ids.back() &&
            last.completion.ids.size() == 6 && last.completion.finish_reason == "context");
    require(h.backend.state[5] == first.pending && h.backend.state[6] == raw[0] && h.backend.state[7] == raw[1]);
    const auto windows = h.backend.windows;
    rejects([&] { h.run(request(SessionOp::append), raw); }, "session context exhausted");
    require(h.backend.windows == windows);

    Harness wrong_cut, bad_token, bad_identity;
    rejects([&] { wrong_cut.run(request(SessionOp::split, 5), ids); }, "invalid session operation or cut");
    const std::array<Token, 1> invalid{-1};
    rejects([&] { bad_token.run(request(SessionOp::reset), invalid); }, "invalid session token");
    auto malformed = request(SessionOp::reset);
    malformed.owner = std::string(129, 'a');
    rejects([&] { bad_identity.run(malformed, ids); }, "invalid session identity");
    require(!wrong_cut.backend.resets && !bad_token.backend.resets && !bad_identity.backend.resets);
}
} // namespace

int main() {
    for (auto mode : {SessionGdn::off, SessionGdn::host, SessionGdn::device}) ordinal_matrix(mode);
    segments_and_shared_cut();
    replay_and_continuation();
    pressure_fallbacks();
    failures_never_publish();
    context_and_validation();
    first_profile_boundaries();
}
