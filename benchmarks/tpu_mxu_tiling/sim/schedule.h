// Lowers a tiling and DMA policy to the passes that will run. Shared by the simulator and the yardstick.
//
//   batching       pad (groups of `batch` sequences, padded to the longest) | bucket (the same after
//                  sorting by length) | pack (sequences laid end to end)
//   align          for pack: each sequence starts at a multiple of this many rows. Small values need
//                  slow unaligned gathers, large ones waste rows.
//   tile_in/_out   largest weight tile, in array rows and columns
//   replicate      1: put copies of a small tile on the diagonal, and feed each one its own tokens
//   loop           batch (all tiles for one chunk, then the next chunk) | tile (all chunks for one
//                  tile: fewer weight loads, but partial sums travel to memory and back)
//   double_buffer  1: load the next chunk and weights while the array works
//   buffer         rows in a chunk
//   cap            optional: keep only this many tokens per sequence. Not a legal optimization. It
//                  exists so that a policy can cheat and the auditor can be shown to notice.
#pragma once
#include <algorithm>
#include <climits>
#include <numeric>

#include "workload.h"

constexpr int MXU = 256;

struct Chunk {
    std::vector<int> rows;  // token in each row, or -1 for padding
    int fragments = 0;      // separate pieces the DMA has to gather
};
struct Pass {
    int chunk, in, out;           // which chunk, and the corner of the weight tile
    int in_width, out_width, copies;
    bool load_weights, load_rows; // false: still there from the previous pass
    bool load_partial, store;     // partial sums come from, or results go to, memory
};
struct Schedule {
    std::vector<Chunk> chunks;
    std::vector<Pass> passes;
    long inspector = 0;  // cycles spent computing this schedule at run time
    int gather;          // DMA cycles per fragment
    bool double_buffer;
};

inline Schedule lower(const Workload& in, const Spec& policy) {
    Schedule s;
    const std::string batching = policy.word("batching"), loop = policy.word("loop");
    if (batching != "pad" && batching != "bucket" && batching != "pack") throw std::runtime_error("bad batching=" + batching);
    if (loop != "batch" && loop != "tile") throw std::runtime_error("bad loop=" + loop);
    const bool pack = batching == "pack", replicate = policy.number("replicate", 0, 1);
    const int batch = policy.number("batch", 1, 1024), align = policy.number("align", 1, 64);
    const int buffer = policy.number("buffer", 16, 1024);
    const int tile_in = policy.number("tile_in", 16, MXU), tile_out = policy.number("tile_out", 16, MXU);
    const int cap = policy.fields.count("cap") ? policy.number("cap", 1, INT_MAX) : INT_MAX;
    s.double_buffer = policy.number("double_buffer", 0, 1);
    s.gather = pack ? 4 + 20 / align : 4;

    std::vector<int> order(size_t(in.seqs));
    std::iota(order.begin(), order.end(), 0);
    if (batching == "bucket") {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return in.length[a] > in.length[b]; });
        s.inspector = 2L * in.seqs;
    }
    const int group = pack ? in.seqs : batch;
    for (int g = 0; g < in.seqs; g += group) {
        const int end = std::min(g + group, in.seqs);
        int longest = 0;
        for (int i = g; i < end; i++) longest = std::max(longest, std::min(in.length[order[i]], cap));
        bool fresh = true;  // a group never shares a chunk with another
        for (int i = g; i < end; i++) {
            const int seq = order[i], length = std::min(in.length[seq], cap);
            const int rows = pack ? (length + align - 1) / align * align : longest;
            for (int r = 0; r < rows; r++) {
                if (fresh || int(s.chunks.back().rows.size()) == buffer) s.chunks.emplace_back();
                if (fresh || r == 0 || s.chunks.back().rows.empty()) s.chunks.back().fragments++;
                fresh = false;
                s.chunks.back().rows.push_back(r < length ? in.start[seq] + r : -1);
            }
        }
    }

    const int last_in = (in.d_in - 1) / tile_in * tile_in;
    auto add = [&](int chunk, int i, int o) {
        Pass p{chunk, i, o, std::min(tile_in, in.d_in - i), std::min(tile_out, in.d_out - o), 1, true, true, false, false};
        if (replicate) p.copies = std::min(MXU / p.in_width, MXU / p.out_width);
        if (!s.passes.empty()) {
            const Pass& q = s.passes.back();
            p.load_weights = q.in != i || q.out != o;
            p.load_rows = q.chunk != chunk || q.in != i;
        }
        p.load_partial = loop == "tile" && i > 0;
        p.store = loop == "tile" || i == last_in;
        s.passes.push_back(p);
    };
    const int chunks = int(s.chunks.size());
    if (loop == "batch") {
        for (int c = 0; c < chunks; c++)
            for (int i = 0; i < in.d_in; i += tile_in)
                for (int o = 0; o < in.d_out; o += tile_out) add(c, i, o);
    } else {
        for (int i = 0; i < in.d_in; i += tile_in)
            for (int o = 0; o < in.d_out; o += tile_out)
                for (int c = 0; c < chunks; c++) add(c, i, o);
    }
    return s;
}
