// What all scoreboards share: reading the golden vectors and counting mismatches.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>

class ScoreboardBase {
   public:
    int failures() const { return failures_; }

    void fail(int cycle, const char* format, ...) {
        if (failures_++ >= 5) return;  // the first few are enough to act on
        if (cycle >= 0) std::printf("cycle %d: ", cycle);
        va_list args;
        va_start(args, format);
        std::vprintf(format, args);
        va_end(args);
        std::printf("\n");
    }

    // Prints the verdict and returns the exit status.
    int report(int checked, int expected) {
        if (checked != expected) fail(-1, "only %d of %d results arrived", checked, expected);
        std::printf("%s: %d/%d checked, %d failure(s)\n", failures_ ? "FAIL" : "PASS", checked, expected, failures_);
        return failures_ ? 1 : 0;
    }

   protected:
    static std::ifstream open(const char* path) {
        std::ifstream in(path);
        if (!in) {
            std::fprintf(stderr, "cannot read %s\n", path);
            std::exit(2);
        }
        return in;
    }

   private:
    int failures_ = 0;
};
