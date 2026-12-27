// The fast yardstick: estimates cycles stage by stage from totals over the schedule.
//
//   proxy WORKLOAD < POLICIES     one policy per line in, one JSON object per line out
//
// It has no clock, no cache, no queues, and computes no outputs. So it can be wrong, and it can be
// gamed: work that a policy leaves out only makes it look faster. The clean room decides.
#include <chrono>
#include <cstdio>
#include <iostream>

#include "schedule.h"

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: proxy WORKLOAD < POLICIES");
    const Workload in{Spec(argv[1])};
    std::vector<long> seen(size_t(in.cols), -1);  // last load group that touched a column
    long group = 0;
    for (std::string line; std::getline(std::cin, line);) {
        const auto started = std::chrono::steady_clock::now();
        const Schedule s = lower(in, Spec(line));
        const double sms = DIES * SMS_PER_DIE;
        double tensor = 0, special = 0, memory = 0, wait = 0, link = 0;
        for (const Warp& warp : s.main) {
            tensor += 16.0 * warp.longest;
            special += 128;
            for (int at = 0; at < warp.longest; at += s.unroll) {
                group++;
                for (const Lane& lane : warp.lanes)
                    for (int k = lane.begin + at; k < std::min(lane.begin + at + s.unroll, lane.end); k++) {
                        const int c = in.col[s.visit[k]];
                        if (seen[size_t(c)] == group) continue;  // merged with another lane's load
                        seen[size_t(c)] = group;
                        memory += 2.0;
                        link += s.home(c) != warp.die ? 2.0 : 0.0;
                    }
                wait += 250;
            }
        }
        for (const Warp& warp : s.finish) {
            tensor += 16.0 * warp.longest;
            special += 128;
            for (const Lane& lane : warp.lanes) memory += 4.0 * lane.end;
            wait += 250;
        }
        tensor /= sms, special /= sms, memory /= 4.0 * sms, wait /= sms * s.resident;
        link *= 0.5 / DIES;  // guess: half of all remote lines are found in the L2
        const double flow = std::max({tensor, memory, link}) + wait;
        const double cycles = double(s.inspector) + 300.0 * (s.finish.empty() ? 1 : 2) +
                              (s.overlap ? std::max(flow, special) : flow + special);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("{\"cycles\": %.1f, \"seconds\": %.9f, \"stages\": {\"tensor\": %.1f, \"special\": %.1f, "
                    "\"memory\": %.1f, \"link\": %.1f, \"latency\": %.1f}}\n",
                    cycles, seconds, tensor, special, memory, link, wait);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "proxy: %s\n", e.what());
    return 2;
}
