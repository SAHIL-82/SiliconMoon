// Every divide must retire once, in order, with the quotient and remainder of the vectors.
#pragma once

#include <cstdint>
#include <vector>

#include "scoreboard_base.h"

struct DivOp {
    uint32_t rs1, rs2, quot, rem;
};

class Scoreboard : public ScoreboardBase {
   public:
    explicit Scoreboard(const char* vectors) {
        std::ifstream in = open(vectors);
        DivOp op;
        while (in >> std::hex >> op.rs1 >> op.rs2 >> op.quot >> op.rem) ops_.push_back(op);
    }

    int size() const { return static_cast<int>(ops_.size()); }
    int retired() const { return retired_; }
    const DivOp& op(int i) const { return ops_[i]; }

    void retire(int cycle, int index, uint32_t quot, uint32_t rem) {
        if (index != retired_) fail(cycle, "op %d retired, expected op %d", index, retired_);
        const DivOp& op = ops_[index];
        if (quot != op.quot || rem != op.rem) {
            fail(cycle, "op %d: %08x / %08x gave quotient %08x remainder %08x, expected %08x and %08x", index,
                 op.rs1, op.rs2, quot, rem, op.quot, op.rem);
        }
        retired_++;
    }

    int finish() { return report(retired_, size()); }

   private:
    std::vector<DivOp> ops_;
    int retired_ = 0;
};
