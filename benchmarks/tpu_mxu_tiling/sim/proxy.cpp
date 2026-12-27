// The fast yardstick: adds up how long each engine would work if it never waited for another.
//
//   proxy WORKLOAD < POLICIES     one policy per line in, one JSON object per line out
//
// It has no clock and no buffers, does not see the engines stall each other, and computes no outputs.
// So it can be wrong, and it can be gamed: work that a policy leaves out only makes it look faster.
// The clean room decides.
#include <chrono>
#include <cstdio>
#include <iostream>

#include "schedule.h"

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: proxy WORKLOAD < POLICIES");
    const Workload in(Spec(argv[1]), false);
    for (std::string line; std::getline(std::cin, line);) {
        const auto started = std::chrono::steady_clock::now();
        const Schedule s = lower(in, Spec(line));
        double weights = 0, read = 0, compute = 0, write = 0;
        for (const Pass& p : s.passes) {
            const Chunk& c = s.chunks[size_t(p.chunk)];
            const double rows = double(c.rows.size());
            if (p.load_weights) weights += p.in_width * p.copies;
            if (p.load_rows) read += c.fragments * s.gather + rows * p.in_width / 256;
            if (p.load_partial) read += rows * p.out_width / 64;
            compute += rows / p.copies;
            if (p.store) write += c.fragments * s.gather + rows * p.out_width / 256;
        }
        const double cycles = double(s.inspector) + (s.double_buffer ? std::max({weights + read, compute, write})
                                                                     : weights + read + compute + write);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("{\"cycles\": %.1f, \"seconds\": %.9f, \"stages\": {\"weights\": %.1f, \"read\": %.1f, "
                    "\"compute\": %.1f, \"write\": %.1f}}\n",
                    cycles, seconds, weights, read, compute, write);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "proxy: %s\n", e.what());
    return 2;
}
