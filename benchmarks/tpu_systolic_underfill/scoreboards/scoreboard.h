// Every output tile must equal A * B from the vectors, in tile order.
#pragma once

#include <vector>

#include "scoreboard_base.h"

constexpr int kN = 4;

struct Beat {
    int a[kN], b[kN];
};
struct Tile {
    std::vector<Beat> beats;
    int c[kN][kN];
};

class Scoreboard : public ScoreboardBase {
   public:
    explicit Scoreboard(const char* vectors) {
        std::ifstream in = open(vectors);
        int length;
        while (in >> length) {
            Tile tile;
            tile.beats.resize(length);
            for (Beat& beat : tile.beats) {
                for (int& v : beat.a) in >> v;
                for (int& v : beat.b) in >> v;
            }
            for (auto& row : tile.c) {
                for (int& v : row) in >> v;
            }
            tiles_.push_back(tile);
        }
    }

    int size() const { return static_cast<int>(tiles_.size()); }
    int received() const { return received_; }
    const Tile& tile(int i) const { return tiles_[i]; }

    void result(int cycle, const int (&c)[kN][kN]) {
        const Tile& tile = tiles_[received_];
        int wrong = 0, row = 0, column = 0;
        for (int i = kN - 1; i >= 0; i--) {
            for (int j = kN - 1; j >= 0; j--) {
                if (c[i][j] != tile.c[i][j]) wrong++, row = i, column = j;
            }
        }
        if (wrong) {
            fail(cycle, "tile %d (%zu beats): %d of 16 elements wrong, first c[%d][%d] = %d, expected %d", received_,
                 tile.beats.size(), wrong, row, column, c[row][column], tile.c[row][column]);
        }
        received_++;
    }

    int finish() { return report(received_, size()); }

   private:
    std::vector<Tile> tiles_;
    int received_ = 0;
};
