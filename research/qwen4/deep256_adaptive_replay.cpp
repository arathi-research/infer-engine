#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int pairs = 40 * 256;
constexpr uint64_t blob = 1703936;
void require(bool v, std::source_location at = std::source_location::current()) {
    if (!v) throw std::runtime_error("inconsistent witness at check " + std::to_string(at.line()));
}
uint64_t number(const std::string& s) {
    require(!s.empty() && (s.size() == 1 || s[0] != '0'));
    uint64_t n = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    require(r.ec == std::errc() && r.ptr == s.data() + s.size());
    return n;
}
std::vector<std::string> words(const std::string& line) {
    require(!line.empty() && line.front() != ' ' && line.back() != ' ');
    std::vector<std::string> out;
    size_t p = 0;
    while (p < line.size()) {
        size_t q = line.find(' ', p);
        if (q == std::string::npos) q = line.size();
        require(q > p);
        out.push_back(line.substr(p, q - p));
        p = q + 1;
    }
    return out;
}
uint32_t bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
float floating(uint64_t u) {
    require(u <= UINT32_MAX);
    uint32_t b = u;
    float f;
    std::memcpy(&f, &b, 4);
    require(std::isfinite(f) && f >= 0);
    return f;
}
template <class F> uint64_t hash_words(F f) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < pairs; ++i) {
        uint32_t v = f(i);
        for (int j = 0; j < 4; ++j) {
            h ^= (v >> (8 * j)) & 255;
            h *= 1099511628211ull;
        }
    }
    return h;
}
struct Counts {
    uint64_t hits = 0, lookups = 0, jobs = 0, groups = 0, rows = 0, h2d = 0, d2h = 0;
    uint64_t dispatches = 0, distinct = 0, useful = 0, reloaded = 0, lagged_rows = 0, drains = 0,
             landings = 0;
};
struct Swap {
    int in, out, slot, kind;
    float gain;
};
struct State {
    std::array<int, pairs> slot{};
    std::array<unsigned char, pairs> ram{}, pin{};
    std::array<float, pairs> usage{};
    std::vector<Swap> pending;
    int age = 0;
    std::array<Counts, 24> counts{};
    std::array<int, pairs> owner{}, arrival{};
    std::array<bool, pairs> admitted{}, incoming{};
    State() {
        owner.fill(-1);
        arrival.fill(-1);
    }
    uint64_t map_hash() const {
        return hash_words([&](int i) { return uint32_t(slot[i]); });
    }
    uint64_t usage_hash() const {
        return hash_words([&](int i) { return bits(usage[i]); });
    }
    void apply(int req, bool forced) {
        require(req >= 0 && !pending.empty());
        ++counts[req].landings;
        counts[req].drains += forced;
        for (auto s : pending) {
            require(slot[s.in] == -1 && owner[s.slot] == -1 && incoming[s.in]);
            slot[s.in] = s.slot;
            owner[s.slot] = s.in;
            incoming[s.in] = false;
            if (s.kind == 2) {
                require(ram[s.in] && !ram[s.out]);
                ram[s.in] = 0;
                ram[s.out] = 1;
            }
        }
        pending.clear();
        age = 0;
    }
    std::vector<Swap> select(float gain, int capacity, int req) {
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int>> c, v;
        for (int l = 0; l < 40; ++l) {
            c.clear();
            v.clear();
            for (int e = 0; e < 256; ++e) {
                int i = l * 256 + e;
                if (slot[i] < 0) {
                    if (usage[i] >= 2.f) c.emplace_back(usage[i], e);
                } else if (!pin[i])
                    v.emplace_back(usage[i], e);
            }
            if (c.empty() || v.empty()) continue;
            std::sort(c.begin(), c.end(), [](auto a, auto b) { return a.first > b.first; });
            size_t n = std::min(c.size(), v.size());
            std::partial_sort(v.begin(), v.begin() + n, v.end(),
                              [](auto a, auto b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (c[i].first < v[i].first + gain) break;
                int in = l * 256 + c[i].second, out = l * 256 + v[i].second;
                swaps.push_back({in, out, slot[out], 0, c[i].first - v[i].first});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        if (swaps.size() > 96) swaps.resize(96);
        int exchanges = 0;
        for (auto& s : swaps) {
            bool exchange = ram[s.in] && !ram[s.out];
            s.kind = exchange ? (exchanges < capacity ? 2 : 0) : 1;
            if (s.kind == 2) ++exchanges;
            if (s.kind) {
                require(slot[s.in] == -1 && s.slot >= 0 && owner[s.slot] == s.out && !incoming[s.in]);
                slot[s.out] = -1;
                owner[s.slot] = -1;
                arrival[s.out] = -1;
                pending.push_back(s);
                incoming[s.in] = true;
                arrival[s.in] = req;
                ++counts[req].h2d;
                counts[req].reloaded += admitted[s.in];
                admitted[s.in] = true;
                if (s.kind == 2) ++counts[req].d2h;
            }
        }
        for (float& x : usage)
            x *= 0.7f;
        return swaps;
    }
};
struct Route {
    int layer, width, nd, miss;
    std::vector<std::array<int, 3>> entries;
};
Route route(std::istream& f) {
    static uint64_t count = 0;
    require(++count <= 4000000);
    std::string line;
    require(bool(std::getline(f, line)) && !f.eof() && line.size() <= 1200);
    auto w = words(line);
    require(w.size() >= 6 && w[4] == "|");
    Route r;
    auto layer = number(w[0]), width = number(w[1]), nd = number(w[2]), miss = number(w[3]);
    require(layer < 40 && width <= 6 && nd <= 48 && miss <= 48);
    r.layer = layer;
    r.width = width;
    r.nd = nd;
    r.miss = miss;
    require(r.layer < 40 && r.width >= 1 && r.width <= 6 && r.nd >= 8 && r.nd <= 8 * r.width &&
            r.miss <= r.nd && w.size() == size_t(5 + r.nd));
    std::array<bool, 256> seen{};
    int rows = 0, misses = 0;
    for (size_t i = 5; i < w.size(); ++i) {
        auto a = w[i].find(':'), b = a == std::string::npos ? a : w[i].find(':', a + 1);
        require(a != std::string::npos && b != std::string::npos &&
                w[i].find(':', b + 1) == std::string::npos);
        uint64_t e = number(w[i].substr(0, a)), n = number(w[i].substr(a + 1, b - a - 1)),
                 s = number(w[i].substr(b + 1));
        require(e < 256 && !seen[e] && n >= 1 && n <= uint64_t(r.width) && s <= 1);
        seen[e] = true;
        rows += n;
        misses += s == 0;
        r.entries.push_back({int(e), int(n), int(s)});
    }
    require(rows == 8 * r.width && misses == r.miss);
    return r;
}
void accumulate(const Route& r, State& a, State& b, int req, bool decode) {
    int jobs[2] = {0, 0};
    State* states[] = {&a, &b};
    if (decode)
        for (auto* s : states) {
            ++s->counts[req].dispatches;
            s->counts[req].distinct += r.nd;
        }
    for (auto e : r.entries) {
        int p = r.layer * 256 + e[0];
        require((a.slot[p] >= 0) == (e[2] == 1));
        for (int k = 0; k < 2; ++k) {
            auto& s = *states[k];
            bool hit = s.slot[p] >= 0;
            for (int j = 0; j < e[1]; ++j)
                s.usage[p] += 1.f;
            require(std::isfinite(s.usage[p]));
            if (hit) {
                require(s.owner[s.slot[p]] == p);
                // Attribute the first useful hit to the request that paid for the transfer.
                if (s.arrival[p] >= 0) {
                    ++s.counts[s.arrival[p]].useful;
                    s.arrival[p] = -1;
                }
            }
            if (decode) {
                auto& c = s.counts[req];
                c.lookups += e[1];
                if (hit)
                    c.hits += e[1];
                else {
                    ++c.jobs;
                    c.rows += e[1];
                    jobs[k] = 1;
                    if (s.incoming[p]) c.lagged_rows += e[1];
                }
            }
        }
    }
    if (decode)
        for (int k = 0; k < 2; ++k)
            states[k]->counts[req].groups += jobs[k];
}
void print_counts(const Counts& c) {
    std::cout << "{\"hits\":" << c.hits << ",\"lookups\":" << c.lookups
              << ",\"offloads\":0,\"cpu_jobs\":" << c.jobs << ",\"cpu_groups\":" << c.groups
              << ",\"cpu_rows\":" << c.rows << ",\"h2d_bytes\":" << c.h2d * blob
              << ",\"d2h_bytes\":" << c.d2h * blob << ",\"dispatches\":" << c.dispatches
              << ",\"distinct\":" << c.distinct << ",\"useful_arrivals\":" << c.useful
              << ",\"readmissions\":" << c.reloaded << ",\"incoming_miss_rows\":" << c.lagged_rows
              << ",\"landings\":" << c.landings << ",\"forced_landings\":" << c.drains << "}";
}
Counts sum(const State& s, int start, int end) {
    Counts x;
    for (int i = start; i < end; ++i) {
        const auto& c = s.counts[i];
        x.hits += c.hits;
        x.lookups += c.lookups;
        x.jobs += c.jobs;
        x.groups += c.groups;
        x.rows += c.rows;
        x.h2d += c.h2d;
        x.d2h += c.d2h;
        x.dispatches += c.dispatches;
        x.distinct += c.distinct;
        x.useful += c.useful;
        x.reloaded += c.reloaded;
        x.lagged_rows += c.lagged_rows;
        x.landings += c.landings;
        x.drains += c.drains;
    }
    return x;
}
} // namespace
int main(int argc, char** argv) {
    try {
        require(argc == 3);
        std::ifstream ev(argv[1], std::ios::binary), rf(argv[2], std::ios::binary);
        require(bool(ev) && bool(rf));
        std::vector<std::vector<std::string>> lines;
        std::string s;
        size_t bytes = 0;
        while (std::getline(ev, s)) {
            require(!ev.eof());
            bytes += s.size() + 1;
            require(bytes <= 128u * 1024 * 1024 && s.size() <= 128u * 1024);
            auto w = words(s);
            require((w[0] == "SLOTS" || w[0] == "RAM" || w[0] == "PIN" || w[0] == "USAGE") ||
                    s.size() <= 8192);
            lines.push_back(std::move(w));
        }
        require(ev.eof() && lines.size() >= 5);
        size_t pos = 0;
        auto get = [&](const char* tag, size_t n) -> const std::vector<std::string>& {
            require(pos < lines.size());
            auto& w = lines[pos++];
            require(w.size() == n && w[0] == tag);
            return w;
        };
        const auto& init = get("INIT", 11);
        require(number(init[1]) == 1 && number(init[2]) == 40 && number(init[3]) == 256);
        uint64_t slot_count = number(init[4]);
        require(slot_count > 0 && slot_count <= pairs && number(init[5]) == 2 && number(init[6]) == 4 &&
                number(init[7]) == bits(0.7f) && number(init[8]) == bits(1.5f) && number(init[9]) == 96);
        int slots = slot_count;
        uint64_t cap64 = number(init[10]);
        require(cap64 <= pairs);
        int capacity = cap64;
        State a, b;
        const auto& sl = get("SLOTS", pairs + 1);
        int assigned = 0;
        for (int i = 0; i < pairs; ++i) {
            if (sl[i + 1] == "-1")
                a.slot[i] = -1;
            else {
                uint64_t x = number(sl[i + 1]);
                require(x < uint64_t(slots) && a.owner[x] == -1);
                a.owner[x] = i;
                a.slot[i] = x;
                ++assigned;
            }
        }
        require(assigned == slots);
        const auto& ram = get("RAM", pairs + 1);
        const auto& pin = get("PIN", pairs + 1);
        const auto& use = get("USAGE", pairs + 1);
        for (int i = 0; i < pairs; ++i) {
            auto r = number(ram[i + 1]), p = number(pin[i + 1]);
            require(r <= 1 && p <= 1);
            a.ram[i] = r;
            a.pin[i] = p;
            a.usage[i] = floating(number(use[i + 1]));
        }
        b = a;
        int req = -1, nextreq = 0;
        uint64_t seq = 0, round = 0, request_round = 0;
        bool drain = false, ticked = false, active = false, need_drain = false;
        while (pos < lines.size()) {
            auto& w = lines[pos];
            const auto& tag = w[0];
            require(!drain || tag == "APPLY");
            require(!ticked || tag == "PRE");
            require(!need_drain || tag == "DRAIN");
            if (tag == "REQUEST") {
                auto x = get("REQUEST", 2);
                require(!active && seq >= 7 && number(x[1]) == uint64_t(nextreq) && nextreq < 24);
                req = nextreq++;
                active = true;
                request_round = round;
                need_drain = true;
                drain = false;
            } else if (tag == "DRAIN") {
                get("DRAIN", 1);
                require(active && need_drain && !drain && !ticked);
                need_drain = false;
                drain = true;
                if (!b.pending.empty()) b.apply(req, true);
                if (a.pending.empty()) drain = false;
            } else if (tag == "APPLY") {
                auto x = get("APPLY", 4);
                bool forced = number(x[1]) == 1;
                require(number(x[1]) <= 1 && !a.pending.empty() && number(x[3]) == a.pending.size());
                if (forced) {
                    require(drain && number(x[2]) == uint64_t(a.age));
                    drain = false;
                } else {
                    require(active && !drain && !ticked && ++a.age == 2 && number(x[2]) == 2);
                    ticked = true;
                }
                a.apply(req, forced);
            } else if (tag == "PRE") {
                const auto& x = get("PRE", 3);
                require(!drain && !need_drain && number(x[1]) == seq++);
                bool decode = pos < lines.size() && lines[pos][0] == "DEC";
                require(active || nextreq == 0);
                require(decode ? active : !ticked && (nextreq == 0 || (req == 0 && round == 0)));
                if (decode) {
                    if (!ticked && !a.pending.empty()) require(++a.age < 2);
                    if (!b.pending.empty() && ++b.age >= 2) b.apply(req, false);
                }
                ticked = false;
                require(number(x[2]) == a.map_hash());
                Route first = route(rf), second = route(rf);
                require(first.layer == 0);
                bool split = second.layer == 0;
                require(second.layer == (split ? 0 : 1) && second.width == first.width &&
                        (!split || first.width == 6));
                int width = first.width * (split ? 2 : 1);
                if (nextreq == 0) {
                    const int startup[] = {1, 2, 3, 4, 5, 6, 12};
                    require(seq <= 7 && width == startup[seq - 1]);
                }
                accumulate(first, a, b, req, decode);
                accumulate(second, a, b, req, decode);
                for (int i = 2; i < 40 * (split ? 2 : 1); ++i) {
                    Route r = route(rf);
                    require(r.layer == i / (split ? 2 : 1) && r.width == first.width);
                    accumulate(r, a, b, req, decode);
                }
                if (decode) {
                    auto d = get("DEC", 3);
                    require(number(d[1]) == ++round && number(d[2]) == uint64_t(width));
                    bool ar = round % 4 == 0 && a.pending.empty(), br = round % 4 == 0 && b.pending.empty();
                    uint64_t snapshot = ar ? a.usage_hash() : 0;
                    std::vector<Swap> as;
                    if (ar) as = a.select(1.5f, capacity, req);
                    if (br) b.select(2.f, capacity, req);
                    if (ar) {
                        auto z = get("ROUND", 5);
                        require(number(z[1]) == round && number(z[2]) == snapshot &&
                                number(z[3]) == as.size());
                        size_t kept = 0;
                        for (auto sw : as)
                            kept += sw.kind != 0;
                        require(number(z[4]) == kept);
                        for (auto sw : as) {
                            auto t = get("SWAP", 6);
                            require(number(t[1]) == uint64_t(sw.in) && number(t[2]) == uint64_t(sw.out) &&
                                    number(t[3]) == uint64_t(sw.slot) && number(t[4]) == bits(sw.gain) &&
                                    number(t[5]) == uint64_t(sw.kind));
                        }
                    }
                }
            } else if (tag == "END") {
                auto x = get("END", 6);
                require(active && round > request_round && !need_drain && !drain && !ticked &&
                        number(x[1]) == uint64_t(req) && number(x[2]) == a.counts[req].hits &&
                        number(x[3]) == a.counts[req].lookups && number(x[4]) == 0 &&
                        number(x[5]) == a.pending.size());
                active = false;
            } else
                require(false);
        }
        require(!active && nextreq == 24 && !drain && !ticked && rf.peek() == std::char_traits<char>::eof());
        std::cout << "{\"stock\":[";
        for (int i = 0; i < 24; ++i) {
            if (i) std::cout << ',';
            print_counts(a.counts[i]);
        }
        std::cout << "],\"gain_2\":[";
        for (int i = 0; i < 24; ++i) {
            if (i) std::cout << ',';
            print_counts(b.counts[i]);
        }
        std::cout << "],\"strata\":[";
        for (int k = 0; k < 2; ++k) {
            int start = k ? 17 : 1, end = k ? 23 : 17;
            if (k) std::cout << ',';
            std::cout << "{\"stock\":";
            print_counts(sum(a, start, end));
            std::cout << ",\"gain_2\":";
            print_counts(sum(b, start, end));
            uint64_t wa = 0, wb = 0;
            for (int i = start; i < end; ++i) {
                wa = std::max(wa, a.counts[i].jobs);
                wb = std::max(wb, b.counts[i].jobs);
            }
            std::cout << ",\"worst_stock_jobs\":" << wa << ",\"worst_gain_2_jobs\":" << wb << '}';
        }
        std::cout << "],\"windows\":" << seq << ",\"decode_windows\":" << round << "}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "replay: " << e.what() << '\n';
        return 1;
    }
}
