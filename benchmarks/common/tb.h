// Shared testbench core: clock, reset, FST tracing and a deterministic PRNG.
//
// One cycle is 10 ns. Inputs are applied while the clock is low and the rising edge comes 5 ns
// later, so in the waveform cycle k has its rising edge at 10k + 5 ns.
//
//     tb->in = ...;       // drive inputs
//     tb.settle();        // clock low, combinational outputs now valid
//     if (tb->out) ...    // observe the handshakes this edge will act on
//     tb.edge();          // rising edge
#pragma once

#include <verilated.h>
#include <verilated_fst_c.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

// xorshift32. The C++ library generators may differ between platforms, this does not.
class Rng {
   public:
    explicit Rng(uint32_t seed) : s_(seed) {}
    uint32_t next() {
        s_ ^= s_ << 13;
        s_ ^= s_ >> 17;
        s_ ^= s_ << 5;
        return s_;
    }
    bool percent(uint32_t p) { return next() % 100 < p; }

   private:
    uint32_t s_;
};

template <class Dut>
class Tb {
   public:
    explicit Tb(const char* fst_path) : dut_(new Dut(&context_)) {
        context_.traceEverOn(true);
        dut_->trace(&fst_, 99);
        fst_.open(fst_path);
        if (!fst_.isOpen()) {
            std::fprintf(stderr, "cannot write %s\n", fst_path);
            std::exit(2);
        }
        dut_->clk = 0;
        dut_->rst_n = 0;
        for (int i = 0; i < 2; i++) {
            settle();
            edge();
        }
        dut_->rst_n = 1;
    }
    ~Tb() {
        fst_.dump(context_.time());
        fst_.close();
        dut_->final();
    }

    Dut* operator->() { return dut_.get(); }
    int cycle() const { return cycle_; }

    void settle() {
        dut_->clk = 0;
        dut_->eval();
    }
    void edge() {
        fst_.dump(context_.time());
        context_.timeInc(5);
        dut_->clk = 1;
        dut_->eval();
        fst_.dump(context_.time());
        context_.timeInc(5);
        cycle_++;
    }

   private:
    VerilatedContext context_;
    std::unique_ptr<Dut> dut_;
    VerilatedFstC fst_;
    int cycle_ = 0;
};

// Every harness is called as `sim VECTORS FST` and exits 0 on pass, 1 on a design failure and
// 2 when it could not run.
inline void check_usage(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s VECTORS FST\n", argv[0]);
        std::exit(2);
    }
}
