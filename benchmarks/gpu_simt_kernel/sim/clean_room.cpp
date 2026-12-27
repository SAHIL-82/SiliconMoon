// Cycle-level simulator of a two-die GPU running the schedule, computing the real outputs as it goes.
//
//   clean_room WORKLOAD POLICY OUTPUT     writes rows x 32 float32, prints cycles and work as JSON
//
// Each SM issues one instruction per cycle, oldest ready warp first, to a tensor core, an SFU or a
// load/store unit. A warp loops until its longest lane is done, so shorter lanes waste tensor core
// time. Loads are merged per 128-byte line within a warp. A die's L2 also merges requests for a line
// that is still in flight. Misses queue for an HBM channel of the die that holds the line, and lines
// of the other die also for the link between the dies.
//
// An output row is written only when its warp executes. Rows that no warp covers stay NaN.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>

#include "schedule.h"

namespace {

constexpr long TENSOR = 16;     // cycles per loop iteration of a warp: 32 lanes x 64 MACs at 128 per cycle
constexpr long TENSOR_LATENCY = 8;
constexpr long SFU = 128;       // 32 lanes x 32 SiLUs at 8 per cycle
constexpr long SFU_LATENCY = 16;
constexpr long L2_HIT = 40, HBM_LATENCY = 160, LINK_LATENCY = 120;
constexpr long HBM_LINE = 2, LINK_LINE = 1;  // cycles a line occupies a channel, or the link
constexpr int CHANNELS = 8;                  // per die
constexpr long PORT = 4;                     // lines a load/store unit issues per cycle
constexpr int WAYS = 16, SETS = 128;         // 256 KB of L2 per die
constexpr long LAUNCH = 300;                 // starting a kernel

// The SFU evaluates the sigmoid by linear interpolation in a table of 16-bit fractions.
struct Sigmoid {
    int table[513];
    Sigmoid() {
        for (int i = 0; i <= 512; i++) table[i] = int(std::lround(65536.0 / (1.0 + std::exp(8.0 - i / 32.0))));
    }
    float operator()(float u) const {
        const int x = int(u * 1024.0f) + 8 * 1024;  // u is a multiple of 1/1024
        if (x <= 0) return float(table[0]) / 65536.0f;
        if (x >= 16 * 1024) return float(table[512]) / 65536.0f;
        const int i = x >> 5, f = x & 31;
        return float(table[i] * (32 - f) + table[i + 1] * f) / (65536.0f * 32.0f);
    }
};

struct Memory {
    struct Way {
        long tag = -1, used = 0, ready = 0;
    };
    std::vector<Way> ways[DIES];
    long channel[DIES][CHANNELS] = {}, link[DIES] = {};
    long hits = 0, misses = 0, remote = 0;

    Memory() {
        for (auto& w : ways) w.resize(size_t(WAYS) * SETS);
    }
    long fetch(long line, int home, int die, long now) {  // returns when the line arrives
        long at = now;
        if (home != die) {
            remote++;
            at = std::max(at, link[die]);
            link[die] = at + LINK_LINE;
            at += LINK_LATENCY;
        }
        long& busy = channel[home][(line ^ (line >> 5)) % CHANNELS];
        at = std::max(at, busy);
        busy = at + HBM_LINE;
        return at + HBM_LATENCY;
    }
    long load(long line, int home, int die, long now) {
        Way* set = &ways[die][size_t((line ^ (line >> 7)) % SETS) * WAYS];
        Way* victim = set;
        for (int i = 0; i < WAYS; i++) {
            if (set[i].tag == line) {
                hits++;
                set[i].used = now;
                return std::max(set[i].ready, now + L2_HIT);
            }
            if (set[i].used < victim->used) victim = &set[i];
        }
        misses++;
        *victim = {line, now, fetch(line, home, die, now + L2_HIT)};
        return victim->ready;
    }
};

struct Machine {
    enum Stage { LOAD, COMPUTE, SPECIAL, STORE, DONE };
    struct Running {
        const Warp* warp;
        int at = 0;  // loop iteration
        Stage stage = LOAD;
        long ready = 0;
        std::vector<float> u, v;  // 32 values per lane
    };
    struct Sm {
        int die;
        long tensor = 0, special = 0, memory = 0;  // when each unit is free again
        std::deque<Running> warps;
    };

    const Workload& in;
    const Schedule& s;
    std::vector<float>& out;
    Memory memory;
    Sigmoid sigmoid;
    std::vector<float> partial_u, partial_v;  // sums over the pieces of split rows
    std::vector<int> landed;
    std::vector<int> lines;
    long now = 0, done = 0;  // `done`: when the last store lands
    long macs = 0, tensor_busy = 0, special_busy = 0;
    bool finishing = false;

    Machine(const Workload& in, const Schedule& s, std::vector<float>& out) : in(in), s(s), out(out) {
        partial_u.assign(size_t(in.rows) * H, 0.0f);
        partial_v = partial_u;
        landed.assign(in.rows, 0);
    }

    int iterations(const Running& r) const { return std::min(s.unroll, r.warp->longest - r.at); }

    void load(Sm& sm, Running& r) {
        long issued = 0, ready = now;
        const int count = iterations(r);
        lines.clear();
        for (const Lane& lane : r.warp->lanes)
            for (int k = lane.begin + r.at; k < std::min(lane.begin + r.at + count, lane.end); k++)
                lines.push_back(finishing ? lane.row : in.col[s.visit[k]]);
        std::sort(lines.begin(), lines.end());
        if (!finishing) lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
        for (int id : lines) {
            for (long half = 0; half < 2; half++, issued++) {  // W and V, or both partial sums
                const long line = 2L * (finishing ? in.cols + id : id) + half;
                ready = std::max(ready, memory.load(line, finishing ? id & 1 : s.home(id), sm.die, now + issued / PORT));
            }
        }
        sm.memory = now + (issued + PORT - 1) / PORT;
        r.ready = std::max(ready, sm.memory);
        r.stage = COMPUTE;
    }

    void compute(Sm& sm, Running& r) {
        const int count = iterations(r);
        for (size_t l = 0; l < r.warp->lanes.size(); l++) {
            const Lane& lane = r.warp->lanes[l];
            float *u = &r.u[l * H], *v = &r.v[l * H];
            if (finishing) {
                if (r.at) continue;  // all pieces have landed, so take their sum at once
                if (landed[lane.row] != s.pieces[lane.row]) throw std::runtime_error("a piece is missing");
                std::copy_n(&partial_u[size_t(lane.row) * H], H, u);
                std::copy_n(&partial_v[size_t(lane.row) * H], H, v);
                continue;
            }
            for (int k = lane.begin + r.at; k < std::min(lane.begin + r.at + count, lane.end); k++) {
                const int e = s.visit[k];
                const float x = in.val[e], *w = &in.w[size_t(in.col[e]) * H], *g = &in.v[size_t(in.col[e]) * H];
                for (int h = 0; h < H; h++) u[h] += x * w[h];
                for (int h = 0; h < H; h++) v[h] += x * g[h];
                macs += 2 * H;
            }
        }
        const long busy = TENSOR * count;
        sm.tensor = now + busy;
        tensor_busy += busy;
        r.ready = now + busy + TENSOR_LATENCY;
        r.at += count;
        r.stage = r.at < r.warp->longest ? LOAD : SPECIAL;
        if (r.stage == SPECIAL && std::none_of(r.warp->lanes.begin(), r.warp->lanes.end(), [](const Lane& l) { return l.whole; }))
            r.stage = STORE;
    }

    void special(Sm& sm, Running& r) {
        for (size_t l = 0; l < r.warp->lanes.size(); l++)
            if (r.warp->lanes[l].whole)
                for (int h = 0; h < H; h++) {
                    float& u = r.u[l * H + h];
                    u = u * sigmoid(u);
                    u = u * r.v[l * H + h];
                }
        sm.special = now + SFU;
        special_busy += SFU;
        r.ready = now + SFU + SFU_LATENCY;
        r.stage = STORE;
    }

    void store(Sm& sm, Running& r) {
        long issued = 0;
        for (size_t l = 0; l < r.warp->lanes.size(); l++) {
            const Lane& lane = r.warp->lanes[l];
            const float *u = &r.u[l * H], *v = &r.v[l * H];
            const int count = lane.whole ? 1 : 2;  // a result, or two partial sums
            for (int i = 0; i < count; i++, issued++)
                done = std::max(done, memory.fetch(lane.row, lane.row & 1, sm.die, now + issued / PORT));
            if (lane.whole) {
                std::copy_n(u, H, &out[size_t(lane.row) * H]);
            } else {
                for (int h = 0; h < H; h++) partial_u[size_t(lane.row) * H + h] += u[h];
                for (int h = 0; h < H; h++) partial_v[size_t(lane.row) * H + h] += v[h];
                landed[lane.row]++;
            }
        }
        sm.memory = now + (issued + PORT - 1) / PORT;
        r.stage = DONE;
    }

    void run(const std::vector<Warp>& warps, bool second) {
        if (warps.empty()) return;
        finishing = second;
        now = std::max(now, done) + LAUNCH;
        std::deque<const Warp*> queue[DIES];
        for (const Warp& w : warps) queue[w.die].push_back(&w);
        std::vector<Sm> sms;
        for (int i = 0; i < DIES * SMS_PER_DIE; i++) {
            sms.emplace_back();
            sms.back().die = i % DIES;
            sms.back().tensor = sms.back().special = sms.back().memory = now;
        }
        for (;; now++) {
            bool busy = false, issued = false;
            for (Sm& sm : sms) {
                if (s.overlap || sm.warps.empty())
                    while (int(sm.warps.size()) < s.resident) {
                        auto& own = queue[sm.die].empty() ? queue[1 - sm.die] : queue[sm.die];
                        if (own.empty()) break;
                        sm.warps.push_back({own.front(), 0, LOAD, now, {}, {}});
                        sm.warps.back().u.assign(own.front()->lanes.size() * H, 0.0f);
                        sm.warps.back().v = sm.warps.back().u;
                        own.pop_front();
                    }
                if (sm.warps.empty()) continue;
                busy = true;
                const bool barrier = !s.overlap && std::any_of(sm.warps.begin(), sm.warps.end(), [](const Running& r) {
                    return r.stage < SPECIAL;
                });
                for (size_t i = 0; i < sm.warps.size(); i++) {
                    Running& r = sm.warps[i];
                    if (r.ready > now) continue;
                    if (r.stage == LOAD && sm.memory <= now) load(sm, r);
                    else if (r.stage == COMPUTE && sm.tensor <= now) compute(sm, r);
                    else if (r.stage == SPECIAL && sm.special <= now && !barrier) special(sm, r);
                    else if (r.stage == STORE && sm.memory <= now && !barrier) store(sm, r);
                    else continue;
                    issued = true;
                    if (r.stage == DONE) sm.warps.erase(sm.warps.begin() + long(i));
                    break;
                }
            }
            if (!busy) break;
            if (!issued) {  // nothing can change before the next unit or warp is ready
                long next = std::numeric_limits<long>::max();
                for (const Sm& sm : sms) {
                    if (sm.warps.empty()) continue;
                    for (long t : {sm.tensor, sm.special, sm.memory})
                        if (t > now) next = std::min(next, t);
                    for (const Running& r : sm.warps)
                        if (r.ready > now) next = std::min(next, r.ready);
                }
                if (next == std::numeric_limits<long>::max()) throw std::runtime_error("deadlock");
                now = next - 1;
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: clean_room WORKLOAD POLICY OUTPUT");
    const Workload in{Spec(argv[1])};
    std::vector<float> out(size_t(in.rows) * H, std::numeric_limits<float>::quiet_NaN());
    const auto started = std::chrono::steady_clock::now();
    const Schedule s = lower(in, Spec(argv[2]));
    Machine gpu(in, s, out);
    gpu.now = s.inspector;
    gpu.run(s.main, false);
    gpu.run(s.finish, true);
    const long cycles = std::max(gpu.now, gpu.done);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    FILE* file = std::fopen(argv[3], "wb");
    if (!file || std::fwrite(out.data(), sizeof(float), out.size(), file) != out.size() || std::fclose(file))
        throw std::runtime_error("cannot write the output");
    const double lanes = double(gpu.macs) / (2.0 * H) * double(TENSOR) / LANES;
    std::printf(
        "{\"cycles\": %ld, \"macs\": %ld, \"seconds\": %.9f, \"utilization\": %.4f, \"detail\": {\"simt_efficiency\": %.4f, "
        "\"l2_hit_rate\": %.4f, \"remote_share\": %.4f, \"tensor_busy\": %.4f, \"sfu_busy\": %.4f, \"warps\": %zu}}\n",
        cycles, gpu.macs, seconds, lanes / double(cycles * DIES * SMS_PER_DIE), lanes / double(std::max(1L, gpu.tensor_busy)),
        double(gpu.memory.hits) / double(std::max(1L, gpu.memory.hits + gpu.memory.misses)),
        double(gpu.memory.remote) / double(std::max(1L, gpu.memory.misses + long(in.rows))),
        double(gpu.tensor_busy) / double(cycles * DIES * SMS_PER_DIE),
        double(gpu.special_busy) / double(cycles * DIES * SMS_PER_DIE), s.main.size() + s.finish.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "clean_room: %s\n", e.what());
    return 2;
}
