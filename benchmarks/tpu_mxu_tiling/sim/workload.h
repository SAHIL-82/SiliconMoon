// A dense int8 layer applied to a batch of ragged sequences: out[t] = x[t] * W for every token t,
// with int32 results.
//
// Sequence lengths have a heavy tail, so padding to the longest one wastes most of a batch. The layer
// widths are not multiples of 256, so fixed tiles leave much of the array empty.
//
// Everything follows from the parameters by integer arithmetic, so the golden reference can rebuild
// the same inputs without this file.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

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
    int seqs, d_in, d_out, tokens = 0;
    std::vector<int> start, length;  // per sequence, in tokens
    std::vector<int8_t> x, w;        // tokens x d_in, d_in x d_out

    // The yardstick only needs the shape, so it skips the values.
    explicit Workload(const Spec& s, bool values = true)
        : seqs(s.number("seqs", 1, 1 << 16)), d_in(s.number("d_in", 1, 1024)), d_out(s.number("d_out", 1, 1024)) {
        const int base = s.number("base", 1, 64), tail = s.number("tail", 0, 5);
        const uint64_t seed = uint64_t(s.number("seed", 0, 1 << 30)) << 8;
        Rng shape{seed + 1}, inputs{seed + 2}, weights{seed + 3};
        for (int i = 0; i < seqs; i++) {
            const uint64_t a = shape.next(), b = shape.next();
            start.push_back(tokens);
            length.push_back(int(uint64_t(base) + a % uint64_t(base)) << __builtin_ctzll(b | (1ull << tail)));
            tokens += length.back();
        }
        if (!values) return;
        fill(x, size_t(tokens) * size_t(d_in), inputs);
        fill(w, size_t(d_in) * size_t(d_out), weights);
    }

private:
    static void fill(std::vector<int8_t>& out, size_t count, Rng& rng) {
        out.resize(count);
        for (size_t i = 0; i < count; i += 8) {
            const uint64_t q = rng.next();
            for (size_t b = 0; b < 8 && i + b < count; b++) out[i + b] = int8_t(uint8_t(q >> (8 * b)));
        }
    }
};
