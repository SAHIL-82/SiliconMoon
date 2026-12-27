// Four warps issue memory ops against a memory unit with variable latency. After a quiet
// start, some ops turn out to sit behind divergent branches and are squashed and replayed.
#include <deque>
#include <vector>

#include "Vdut.h"
#include "scoreboard.h"
#include "tb.h"

struct PendingOp {
    int due;  // cycle at which the op may complete
    uint32_t threads;
};

int main(int argc, char** argv) {
    check_usage(argc, argv);
    Scoreboard sb(argv[1]);
    Tb<Vdut> tb(argv[2]);
    Rng rng(0x6b);

    std::deque<PendingOp> memory;
    int issuing = -1;                          // warp now in the issue stage
    std::vector<int> paths_left(sb.warps());  // sides of a divergent branch still to run, per warp

    while (!sb.done() && tb.cycle() < 5000) {
        uint32_t req = 0, path_done = 0;
        for (int w = 0; w < sb.warps(); w++) {
            // The op in the issue stage may yet be replayed, so its warp offers nothing new.
            if (w == issuing) continue;
            // A path ends only when none of its ops is waiting or in the issue stage.
            if (paths_left[w] > 0 && rng.percent(40)) {
                path_done |= 1u << w;
                paths_left[w]--;
            } else if (sb.remaining(w) > 0) {
                req |= 1u << w;
            }
        }
        tb->warp_req = req;
        tb->path_done = path_done;
        tb->br_vld = issuing >= 0 && tb.cycle() > 40 && rng.percent(40);
        tb->br_taken = rng.next() & 0xf;
        tb->rsp_vld = !memory.empty() && memory.front().due <= tb.cycle();
        tb->rsp_threads = tb->rsp_vld ? memory.front().threads : 0;
        tb.settle();

        if (tb->rsp_vld) memory.pop_front();
        if (tb->squash) paths_left[issuing] = 2;
        if (tb->mem_vld) {
            sb.issue(tb.cycle(), tb->mem_warp);
            uint32_t threads = 0;
            for (int t = 0; t < 4; t++) threads += tb->mem_tmask >> t & 1;
            memory.push_back({tb.cycle() + 3 + static_cast<int>(rng.next() % 6), threads});
        }
        issuing = -1;
        for (int w = 0; w < sb.warps(); w++) {
            if (tb->warp_gnt >> w & 1) issuing = w;
        }
        const bool stuck =
            sb.deadlocked(tb.cycle(), tb->mem_vld || tb->warp_gnt, static_cast<int>(memory.size()));
        tb.edge();
        if (stuck) break;
    }
    return sb.finish();
}
