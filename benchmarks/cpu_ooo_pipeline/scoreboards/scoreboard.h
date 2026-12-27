// Every instruction must issue in program order with the operands of the vectors. A trap may
// interrupt the program anywhere, and may cancel the last instruction if that is a divide, which
// must then issue again after the handler.
#pragma once

#include <cstdint>
#include <map>

#include "scoreboard_base.h"

struct Instr {
    uint32_t word, reads, a, b;
};

class Scoreboard : public ScoreboardBase {
   public:
    explicit Scoreboard(const char* vectors) {
        std::ifstream in = open(vectors);
        uint32_t pc;
        Instr i;
        while (in >> std::hex >> pc >> i.word >> i.reads >> i.a >> i.b) {
            program_[pc] = i;
            if (pc >= kReset) size_++;
        }
    }

    bool done() const { return issued_ == size_; }
    bool has(uint32_t pc) const { return program_.count(pc) != 0; }
    uint32_t fetch(uint32_t pc) const { return has(pc) ? program_.at(pc).word : 0; }

    void issue(int cycle, uint32_t pc, uint32_t a, uint32_t b) {
        if (pc != next_) fail(cycle, "issued pc %08x, expected %08x", pc, next_);
        if (!has(pc)) return;
        const Instr& i = program_.at(pc);
        if (i.reads && (a != i.a || b != i.b)) {
            fail(cycle, "pc %08x read %08x and %08x, expected %08x and %08x", pc, a, b, i.a, i.b);
        }
        last_ = pc;
        next_ = i.word == kMret ? epc_ : pc + 4;
        if (pc >= kReset) issued_ = static_cast<int>(pc - kReset) / 4 + 1;
    }

    void trap(int cycle, uint32_t epc, bool cancel) {
        const uint32_t expected = cancel ? last_ : next_;
        const bool divide = (fetch(last_) >> 25) == 1;
        if (epc != expected || (cancel && !divide)) fail(cycle, "trap saved pc %08x, expected %08x", epc, expected);
        epc_ = expected;
        next_ = 0;
    }

    int finish() { return report(issued_, size_); }

   private:
    static constexpr uint32_t kReset = 0x88, kMret = 0x30200073;
    std::map<uint32_t, Instr> program_;
    int size_ = 0, issued_ = 0;
    uint32_t next_ = kReset, last_ = 0, epc_ = 0;
};
