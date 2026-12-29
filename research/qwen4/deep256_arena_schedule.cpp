// Reuse the unchanged #50 floating-point selector, map, and physical route reader.
#define main deep256_gain_replay_main
#include "deep256_adaptive_replay.cpp"
#undef main

namespace {
class Events {
public:
    explicit Events(const char* path) : input(path, std::ios::binary) { require(bool(input)); next(); }
    bool is(const char* tag) const { return !line.empty() && line.front() == tag; }
    bool done() const { return line.empty(); }
    std::vector<std::string> take(const char* tag, size_t fields) {
        require(is(tag) && line.size() == fields + 1);
        auto value = std::move(line);
        next();
        return value;
    }

private:
    std::ifstream input;
    std::vector<std::string> line;
    size_t bytes = 0;
    void next() {
        std::string text;
        if (!std::getline(input, text)) {
            require(input.eof() && !input.bad());
            line.clear();
            return;
        }
        bytes += text.size() + 1;
        require(!input.eof() && bytes <= 128u * 1024 * 1024 && text.size() <= 128u * 1024);
        line = words(text);
        require(text.size() <= 8192 || is("SLOTS") || is("RAM") || is("PIN") || is("USAGE"));
    }
};

struct Changes {
    uint64_t windows = 0, changed_windows = 0, pair_observations = 0, slot_observations = 0;
    uint64_t end_pairs = 0, end_slots = 0, stock_rounds = 0, arena_rounds = 0, trimmed = 0;
    uint64_t different_choices = 0, different_admissions = 0;

    void observe(const State& a, const State& b, int slots, bool end) {
        uint64_t p = 0, s = 0;
        for (int i = 0; i < pairs; ++i) p += a.slot[i] != b.slot[i];
        for (int i = 0; i < slots; ++i) s += a.owner[i] != b.owner[i];
        if (end) {
            end_pairs = p;
            end_slots = s;
        } else {
            ++windows;
            changed_windows += p != 0;
            pair_observations += p;
            slot_observations += s;
        }
    }

    void print() const {
        std::cout << "{\"windows\":" << windows << ",\"changed_windows\":" << changed_windows
                  << ",\"changed_pair_observations\":" << pair_observations
                  << ",\"changed_slot_observations\":" << slot_observations
                  << ",\"changed_end_pairs\":" << end_pairs << ",\"changed_end_slots\":" << end_slots
                  << ",\"stock_rounds\":" << stock_rounds << ",\"arena_rounds\":" << arena_rounds
                  << ",\"stock_trimmed\":" << trimmed << ",\"different_choices\":" << different_choices
                  << ",\"different_admissions\":" << different_admissions << '}';
    }
};

bool same_choice(const Swap& a, const Swap& b) {
    return a.in == b.in && a.out == b.out && a.slot == b.slot && bits(a.gain) == bits(b.gain);
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3);
        Events events(argv[1]);
        std::ifstream routes(argv[2], std::ios::binary);
        require(bool(routes));
        const auto init = events.take("INIT", 10);
        constexpr int slots = 9400, lag = 2, interval = 4;
        constexpr float gain = 1.5f;
        require(number(init[1]) == 1 && number(init[2]) == 40 && number(init[3]) == 256 &&
                number(init[4]) == slots && number(init[5]) == lag && number(init[6]) == interval &&
                number(init[7]) == bits(0.7f) && number(init[8]) == bits(gain) && number(init[9]) == 96);
        const auto cap = number(init[10]);
        require(cap <= pairs);
        const auto sl = events.take("SLOTS", pairs), ram = events.take("RAM", pairs),
                   pin = events.take("PIN", pairs), use = events.take("USAGE", pairs);
        State stock;
        int assigned = 0, ram_pairs = 0;
        for (int p = 0; p < pairs; ++p) {
            stock.slot[p] = -1;
            if (sl[p + 1] != "-1") {
                const auto s = number(sl[p + 1]);
                require(s < slots && stock.owner[s] == -1);
                stock.slot[p] = int(s);
                stock.owner[s] = p;
                ++assigned;
            }
            const auto r = number(ram[p + 1]), v = number(pin[p + 1]);
            require(r <= 1 && v <= 1);
            stock.ram[p] = r;
            stock.pin[p] = v;
            stock.usage[p] = floating(number(use[p + 1]));
            ram_pairs += int(r);
        }
        require(assigned == slots);
        State arena = stock;
        // Blocking adapt() picks without looking at backing when fetch and helper tiers
        // are off. Non-mapped full RAM has a stable copy of every pair; resident_stage_swaps
        // then has no complement to exchange and cannot trim. This is not async a_pick().
        arena.ram.fill(1);
        uint64_t seq = 0, round = 0, landed = 0, staged = 0;
        auto apply = [&](int req, bool forced) {
            const bool a = !stock.pending.empty() && (forced || ++stock.age == lag);
            const bool b = !arena.pending.empty() && (forced || ++arena.age == lag);
            if (a) {
                const auto x = events.take("APPLY", 3);
                require(number(x[1]) == uint64_t(forced) && number(x[2]) == uint64_t(stock.age) &&
                        number(x[3]) == stock.pending.size());
                landed += stock.pending.size();
                stock.apply(req, forced);
            }
            if (b) arena.apply(req, forced);
        };
        auto window = [&](const std::vector<std::string>& pre, int req, bool decode) {
            require(number(pre[1]) == seq++ && number(pre[2]) == stock.map_hash());
            Route first = route(routes), second = route(routes);
            bool split = second.layer == 0;
            require(first.layer == 0 && second.layer == (split ? 0 : 1) && second.width == first.width &&
                    (!split || first.width == 6));
            accumulate(first, stock, arena, req, decode);
            accumulate(second, stock, arena, req, decode);
            for (int i = 2, groups = split ? 2 : 1; i < 40 * groups; ++i) {
                Route r = route(routes);
                require(r.layer == i / groups && r.width == first.width);
                accumulate(r, stock, arena, req, decode);
            }
            return first.width * (split ? 2 : 1);
        };
        for (int width : {1, 2, 3, 4, 5, 6, 12})
            require(window(events.take("PRE", 2), -1, false) == width);

        std::array<Changes, 24> changes{};
        for (int req = 0; req < 24; ++req) {
            auto& report = changes[req];
            require(number(events.take("REQUEST", 1)[1]) == uint64_t(req));
            events.take("DRAIN", 0); // present even when only the arena can have pending swaps
            apply(req, true);
            const auto request_round = round;
            while (!events.is("END")) {
                // A PRE not followed by DEC is a warm prompt window, before the first decode.
                // If stock has a natural APPLY it must be consumed before reading that PRE.
                const bool before_pre = events.is("APPLY");
                if (before_pre) apply(req, false);
                const auto pre = events.take("PRE", 2);
                const bool decode = events.is("DEC");
                if (!decode) require(req == 0 && round == 0 && !before_pre);
                else if (!before_pre) apply(req, false); // an unrecorded stock landing is an error
                report.observe(stock, arena, slots, false);
                const int width = window(pre, req, decode);
                if (!decode) continue;
                const auto dec = events.take("DEC", 2);
                require(number(dec[1]) == ++round && number(dec[2]) == uint64_t(width));
                if (round % interval != 0) continue;
                const bool a = stock.pending.empty(), b = arena.pending.empty();
                if (!a && !b) continue;
                report.stock_rounds += a;
                report.arena_rounds += b;
                std::vector<Swap> as, bs;
                if (a) {
                    const auto snapshot = stock.usage_hash();
                    as = stock.select(gain, int(cap), req);
                    const auto z = events.take("ROUND", 4);
                    require(number(z[1]) == round && number(z[2]) == snapshot && number(z[3]) == as.size() &&
                            number(z[4]) == stock.pending.size());
                    staged += stock.pending.size();
                    report.trimmed += as.size() - stock.pending.size();
                    for (const auto& sw : as) {
                        const auto t = events.take("SWAP", 5);
                        require(number(t[1]) == uint64_t(sw.in) && number(t[2]) == uint64_t(sw.out) &&
                                number(t[3]) == uint64_t(sw.slot) && number(t[4]) == bits(sw.gain) &&
                                number(t[5]) == uint64_t(sw.kind));
                    }
                }
                if (b) bs = arena.select(gain, 0, req);
                report.different_choices += a != b || !std::equal(as.begin(), as.end(), bs.begin(), bs.end(), same_choice);
                report.different_admissions += a != b || !std::equal(stock.pending.begin(), stock.pending.end(),
                    arena.pending.begin(), arena.pending.end(), same_choice);
            }
            const auto end = events.take("END", 5);
            const auto& c = stock.counts[req];
            require(round > request_round && number(end[1]) == uint64_t(req) && number(end[2]) == c.hits &&
                    number(end[3]) == c.lookups && number(end[4]) == 0 && number(end[5]) == stock.pending.size());
            report.observe(stock, arena, slots, true);
        }
        require(events.done() && routes.peek() == std::char_traits<char>::eof());
        std::cout << "{\"version\":1,\"launches\":" << seq << ",\"decode_windows\":" << round
                  << ",\"stock_staged\":" << staged << ",\"stock_applied\":" << landed
                  << ",\"stock_pending\":" << stock.pending.size() << ",\"arena_pending\":" << arena.pending.size()
                  << ",\"exchange_capacity\":" << cap << ",\"stock_backed_pairs\":" << ram_pairs << ",\"requests\":[";
        for (size_t i = 0; i < changes.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << "{\"stock\":";
            print_counts(stock.counts[i]);
            std::cout << ",\"arena\":";
            print_counts(arena.counts[i]);
            std::cout << ",\"maps\":";
            changes[i].print();
            std::cout << '}';
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "arena replay: " << e.what() << '\n';
        return 1;
    }
}
