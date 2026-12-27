// Lowers a scheduling policy to the warps that will run. Shared by the simulator and the yardstick.
//
//   order      which rows share a warp: natural | nnz (similar length) | home (same die) | home_nnz
//   placement  which die holds a weight row: interleave (blocks of 16) | range (lower and upper half)
//   affinity   1: a warp runs on the die that holds most of its weights
//   split      rows longer than this are cut into pieces, added up by a second kernel (0: never)
//   unroll     loop iterations whose loads are issued together
//   colsort    1: visit the nonzeros of a row by ascending column, so that lanes share more lines
//   overlap    1: tensor core and SFU work of different warps may overlap; 0: a barrier separates them
//   resident   warps an SM holds at a time
//   cap        optional: stop each row after this many nonzeros. Not a legal optimization. It exists
//              so that a policy can cheat and the auditor can be shown to notice.
#pragma once
#include <algorithm>
#include <climits>
#include <numeric>

#include "workload.h"

constexpr int LANES = 32, DIES = 2, SMS_PER_DIE = 4;

struct Lane {
    int row, begin, end;  // range of nonzeros
    bool whole;           // false: a piece of a split row
};
struct Warp {
    int die = 0, longest = 0;
    std::vector<Lane> lanes;
};
struct Schedule {
    std::vector<int> visit;  // order in which nonzeros are visited
    std::vector<Warp> main, finish;
    std::vector<int> pieces;  // per row; 0 if it was not split
    long inspector = 0;       // cycles spent computing this schedule at run time
    int unroll, resident;
    bool overlap, range;
    int cols;

    int home(int col) const { return range ? col >= cols / 2 : (col >> 4) & 1; }
};

inline Schedule lower(const Workload& in, const Spec& policy) {
    Schedule s;
    const std::string order = policy.word("order"), placement = policy.word("placement");
    const bool by_length = order == "nnz" || order == "home_nnz", by_home = order == "home" || order == "home_nnz";
    if (!by_length && !by_home && order != "natural") throw std::runtime_error("bad order=" + order);
    if (placement != "range" && placement != "interleave") throw std::runtime_error("bad placement=" + placement);
    const bool affinity = policy.number("affinity", 0, 1), colsort = policy.number("colsort", 0, 1);
    const int split = policy.number("split", 0, 1 << 16);
    const int cap = policy.fields.count("cap") ? policy.number("cap", 1, INT_MAX) : INT_MAX;
    s.unroll = policy.number("unroll", 1, 16);
    s.resident = policy.number("resident", 1, 16);
    s.overlap = policy.number("overlap", 0, 1);
    s.range = placement == "range";
    s.cols = in.cols;

    s.visit.resize(in.col.size());
    std::iota(s.visit.begin(), s.visit.end(), 0);
    if (colsort) {
        for (int r = 0; r < in.rows; r++)
            std::sort(s.visit.begin() + in.start[r], s.visit.begin() + in.start[r + 1],
                      [&](int a, int b) { return in.col[a] != in.col[b] ? in.col[a] < in.col[b] : a < b; });
        s.inspector += long(in.col.size()) / 64;
    }
    if (by_length || by_home) s.inspector += in.rows / 8;

    struct Piece {
        Lane lane;
        int upper;  // how many of its weights die 1 holds
    };
    std::vector<Piece> pieces;
    s.pieces.assign(in.rows, 0);
    for (int r = 0; r < in.rows; r++) {
        const int begin = in.start[r], end = begin + std::min(in.start[r + 1] - begin, cap);
        const bool cut = split && end - begin > split;
        for (int at = begin; at < end; at += cut ? split : end - begin) {
            Piece p{{r, at, cut ? std::min(at + split, end) : end, !cut}, 0};
            if (by_home || affinity)
                for (int k = p.lane.begin; k < p.lane.end; k++) p.upper += s.home(in.col[s.visit[k]]);
            pieces.push_back(p);
            s.pieces[r] += cut;
        }
    }
    auto die = [](const Piece& p) { return 2 * p.upper > p.lane.end - p.lane.begin; };
    std::stable_sort(pieces.begin(), pieces.end(), [&](const Piece& a, const Piece& b) {
        if (by_home && die(a) != die(b)) return die(a) < die(b);
        return by_length && a.lane.end - a.lane.begin > b.lane.end - b.lane.begin;
    });
    long upper = 0, total = 0;
    for (size_t i = 0; i < pieces.size(); i++) {
        const bool full = s.main.empty() || s.main.back().lanes.size() == LANES;
        if (full || (by_home && die(pieces[i]) != die(pieces[i - 1]))) {
            s.main.emplace_back();
            s.main.back().die = int(s.main.size() - 1) % DIES;
            upper = total = 0;
        }
        Warp& warp = s.main.back();
        warp.lanes.push_back(pieces[i].lane);
        warp.longest = std::max(warp.longest, pieces[i].lane.end - pieces[i].lane.begin);
        upper += pieces[i].upper;
        total += pieces[i].lane.end - pieces[i].lane.begin;
        if (affinity) warp.die = 2 * upper > total;
    }
    for (int r = 0; r < in.rows; r++) {
        if (!s.pieces[r]) continue;
        if (s.finish.empty() || s.finish.back().lanes.size() == LANES) {
            s.finish.emplace_back();
            s.finish.back().die = int(s.finish.size() - 1) % DIES;
        }
        s.finish.back().lanes.push_back({r, 0, s.pieces[r], true});
        s.finish.back().longest = std::max(s.finish.back().longest, s.pieces[r]);
    }
    return s;
}
