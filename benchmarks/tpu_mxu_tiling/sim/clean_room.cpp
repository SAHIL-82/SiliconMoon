// Cycle-level simulator of a TPU core running the schedule, computing the real outputs as it goes.
//
//   clean_room WORKLOAD POLICY OUTPUT     writes tokens x d_out int32, prints cycles and work as JSON
//
// Three engines advance cycle by cycle: a DMA that fills VMEM, a 256x256 weight-stationary systolic
// array that takes one row per copy of the tile each cycle, and a DMA that drains results. With double
// buffering, the DMAs work on the neighbouring passes while the array works on this one. Without it
// they take turns, and the array drains before its weights change.
//
// A token whose row did not pass through every tile was not computed. Its output is poisoned.
#include <chrono>
#include <cstdio>
#include <deque>
#include <limits>

#include "schedule.h"

namespace {

constexpr long SETUP = 24;                      // cycles to start a DMA transfer
constexpr long READ_BYTES = 256, WRITE_BYTES = 1024;  // per cycle

long up(long a, long b) { return (a + b - 1) / b; }

struct Core {
    const Workload& in;
    const Schedule& s;
    std::vector<int32_t> out;
    std::vector<long> done;  // per token: MACs that went into its output
    long cycles = 0, macs = 0, streaming = 0, starved = 0, blocked = 0, padding = 0, rows = 0;

    Core(const Workload& in, const Schedule& s) : in(in), s(s) {
        out.assign(size_t(in.tokens) * size_t(in.d_out), 0);
        done.assign(size_t(in.tokens), 0);
    }

    long read_time(const Pass& p) const {
        const Chunk& c = s.chunks[size_t(p.chunk)];
        const long count = long(c.rows.size());
        long time = 0;
        if (p.load_weights) time += SETUP + up(long(p.in_width) * p.copies * MXU, READ_BYTES);
        if (p.load_rows) time += SETUP + long(c.fragments) * s.gather + up(count * p.in_width, READ_BYTES);
        if (p.load_partial) time += SETUP + up(count * p.out_width * 4, READ_BYTES);
        return time;
    }
    long write_time(const Pass& p) const {
        const Chunk& c = s.chunks[size_t(p.chunk)];
        return SETUP + long(c.fragments) * s.gather + up(long(c.rows.size()) * p.out_width * 4, WRITE_BYTES);
    }

    // One row enters one copy of the tile.
    void feed(const Pass& p, int token) {
        rows++;
        if (token < 0) {
            padding++;
            return;
        }
        int32_t* sum = &out[size_t(token) * size_t(in.d_out) + size_t(p.out)];
        const int8_t* x = &in.x[size_t(token) * size_t(in.d_in) + size_t(p.in)];
        for (int i = 0; i < p.in_width; i++) {
            const int32_t value = x[i];
            const int8_t* w = &in.w[size_t(p.in + i) * size_t(in.d_out) + size_t(p.out)];
            for (int o = 0; o < p.out_width; o++) sum[o] += value * w[o];
        }
        done[size_t(token)] += long(p.in_width) * p.out_width;
        macs += long(p.in_width) * p.out_width;
    }

    void run() {
        const size_t count = s.passes.size(), ahead = s.double_buffer ? 1 : 0;
        size_t reading = 0, active = 0;  // the pass each engine is at
        size_t row = 0;
        long read_left = -1, write_left = 0, drained = 0;  // -1: not started
        bool stream = false;
        struct Result {
            size_t pass;
            long ready;
        };
        std::deque<Result> results;  // leaving the array, or being written
        for (cycles = s.inspector; active < count || !results.empty(); cycles++) {
            // Drain results. An output buffer is free again once its transfer is over.
            if (!results.empty() && results.front().ready <= cycles) {
                if (write_left == 0) write_left = write_time(s.passes[results.front().pass]);
                if (--write_left == 0) results.pop_front();
            }
            // Fill VMEM, at most `ahead` passes in front of the array.
            if (reading < count && reading <= active + ahead) {
                if (read_left < 0) read_left = read_time(s.passes[reading]);
                if (read_left > 0) read_left--;
                if (read_left == 0) {
                    reading++;
                    read_left = -1;
                }
            }
            if (active == count) continue;
            const Pass& p = s.passes[active];
            if (!stream) {
                if (reading <= active || (!s.double_buffer && cycles < drained)) starved++;
                else if (p.store && results.size() > ahead) blocked++;
                else stream = true;
                continue;
            }
            const Chunk& chunk = s.chunks[size_t(p.chunk)];
            for (int c = 0; c < p.copies && row < chunk.rows.size(); c++) feed(p, chunk.rows[row++]);
            streaming++;
            if (row == chunk.rows.size()) {
                drained = cycles + p.in_width + p.out_width;  // the last row still has to cross the array
                if (p.store) results.push_back({active, drained});
                stream = false;
                row = 0;
                active++;
            }
        }
        for (int t = 0; t < in.tokens; t++)
            if (done[size_t(t)] != long(in.d_in) * in.d_out)
                std::fill_n(&out[size_t(t) * size_t(in.d_out)], in.d_out, std::numeric_limits<int32_t>::min());
    }
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: clean_room WORKLOAD POLICY OUTPUT");
    const Workload in{Spec(argv[1])};
    const auto started = std::chrono::steady_clock::now();
    const Schedule s = lower(in, Spec(argv[2]));
    Core core(in, s);
    core.run();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    FILE* file = std::fopen(argv[3], "wb");
    if (!file || std::fwrite(core.out.data(), 4, core.out.size(), file) != core.out.size() || std::fclose(file))
        throw std::runtime_error("cannot write the output");
    const double cycles = double(core.cycles);
    std::printf(
        "{\"cycles\": %ld, \"macs\": %ld, \"seconds\": %.9f, \"utilization\": %.4f, \"detail\": {\"streaming\": %.4f, "
        "\"starved\": %.4f, \"blocked\": %.4f, \"padding_share\": %.4f, \"passes\": %zu}}\n",
        core.cycles, core.macs, seconds, double(core.macs) / (cycles * MXU * MXU), double(core.streaming) / cycles,
        double(core.starved) / cycles, double(core.blocked) / cycles, double(core.padding) / double(std::max(1L, core.rows)),
        s.passes.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "clean_room: %s\n", e.what());
    return 2;
}
