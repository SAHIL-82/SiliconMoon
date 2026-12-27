// Every warp's memory ops must each reach memory exactly once, and the scheduler must never
// stop while work is waiting and the memory unit is empty.
#pragma once

#include <vector>

#include "scoreboard_base.h"

class Scoreboard : public ScoreboardBase {
   public:
    static constexpr int kStallLimit = 64;

    explicit Scoreboard(const char* vectors) {
        std::ifstream in = open(vectors);
        int warp, ops;
        while (in >> warp >> ops) {
            remaining_.push_back(ops);
            total_ += ops;
        }
    }

    int warps() const { return static_cast<int>(remaining_.size()); }
    int remaining(int warp) const { return remaining_[warp]; }
    bool done() const { return issued_ == total_; }

    void issue(int cycle, int warp) {
        if (remaining_[warp]-- <= 0) fail(cycle, "warp %d issued more ops than it has", warp);
        issued_++;
    }

    // Call once per cycle. Returns true when the design has deadlocked.
    bool deadlocked(int cycle, bool progress, int outstanding) {
        idle_ = progress || outstanding > 0 ? 0 : idle_ + 1;
        if (idle_ < kStallLimit) return false;
        fail(cycle, "deadlock: %d ops waiting, memory unit empty, nothing issued for %d cycles", total_ - issued_,
             idle_);
        return true;
    }

    int finish() { return report(issued_, total_); }

   private:
    std::vector<int> remaining_;
    int total_ = 0, issued_ = 0, idle_ = 0;
};
