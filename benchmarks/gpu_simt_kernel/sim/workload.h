// A sparse SwiGLU layer: out[r] = silu(sum x*W[c]) * (sum x*V[c]) over the nonzeros (c, x) of row r.
//
// Row lengths have a heavy tail, which is what makes warps diverge. Most columns of a row lie in one
// half of the weights, which is what makes it matter on which die the row runs.
//
// Everything follows from the parameters by integer arithmetic, so the golden reference can rebuild
// the same inputs without this file. Values are short binary fractions: every sum is exact in
// float32, and the result does not depend on the order of the additions.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int H = 32;  // hidden width: one row of W or V is one 128-byte line

struct Rng {  // splitmix64
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// "key=value,key=value"
struct Spec {
    std::map<std::string, std::string> fields;
    explicit Spec(const std::string& text) {
        for (size_t at = 0; at < text.size();) {
            size_t end = std::min(text.find(',', at), text.size()), eq = text.find('=', at);
            if (eq == std::string::npos || eq >= end) throw std::runtime_error("malformed spec: " + text);
            fields[text.substr(at, eq - at)] = text.substr(eq + 1, end - eq - 1);
            at = end + 1;
        }
    }
    std::string word(const std::string& key) const {
        auto it = fields.find(key);
        if (it == fields.end()) throw std::runtime_error("missing " + key);
        return it->second;
    }
    int number(const std::string& key, int low, int high) const {
        const std::string text = word(key);
        char* end = nullptr;
        long value = std::strtol(text.c_str(), &end, 10);
        if (text.empty() || *end || value < low || value > high) throw std::runtime_error("bad " + key + "=" + text);
        return int(value);
    }
};

struct Workload {
    int rows, cols;
    std::vector<int> start, col;  // CSR
    std::vector<float> val, w, v;

    explicit Workload(const Spec& s) : rows(s.number("rows", 1, 1 << 16)), cols(s.number("cols", 32, 1 << 16)) {
        const int base = s.number("base", 1, 16), tail = s.number("tail", 0, 5), local = s.number("local", 0, 256);
        const uint64_t seed = uint64_t(s.number("seed", 0, 1 << 30)) << 8;
        Rng shape{seed + 1}, entries{seed + 2}, weights{seed + 3};
        const int half = cols / 2;
        start.push_back(0);
        for (int r = 0; r < rows; r++) {
            const uint64_t a = shape.next(), b = shape.next();
            const int doublings = __builtin_ctzll(b | (1ull << tail));
            const int home = int(b >> 63), nnz = int(uint64_t(base) + a % uint64_t(base)) << doublings;
            for (int k = 0; k < nnz; k++) {
                const uint64_t q = entries.next();
                const int side = int(q & 255) < local ? home : 1 - home;
                const int span = (q >> 8) & 1 ? half / 16 : half;  // half of all accesses hit a small hot set
                col.push_back(side * half + int((q >> 16) % uint64_t(span)));
                val.push_back(float(int((q >> 9) & 127) - 64) / 16.0f);
            }
            start.push_back(int(col.size()));
        }
        for (auto* table : {&w, &v}) {
            table->resize(size_t(cols) * H);
            for (size_t i = 0; i < table->size(); i += 8) {
                const uint64_t q = weights.next();
                for (int b = 0; b < 8; b++) (*table)[i + b] = float(int((q >> (8 * b)) & 127) - 64) / 64.0f;
            }
        }
    }
};
