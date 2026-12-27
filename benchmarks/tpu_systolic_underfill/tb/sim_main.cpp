// Streams tiles of different lengths into the array. The DMA keeps up for the first two tiles
// and underfills after that. While `in_vld` is low the data bus carries junk.
#include "Vdut.h"
#include "scoreboard.h"
#include "tb.h"

namespace {
constexpr int kAccWidth = 24;

int element(const VlWide<12>& bits, int index) {
    uint32_t value = 0;
    for (int b = 0; b < kAccWidth; b++) {
        const int pos = index * kAccWidth + b;
        value |= (bits[pos / 32] >> (pos % 32) & 1u) << b;
    }
    return static_cast<int32_t>(value << (32 - kAccWidth)) >> (32 - kAccWidth);
}
}  // namespace

int main(int argc, char** argv) {
    check_usage(argc, argv);
    Scoreboard sb(argv[1]);
    Tb<Vdut> tb(argv[2]);
    Rng rng(0x79);

    int tile = 0, beat = 0;  // next beat to send
    while (sb.received() < sb.size() && tb.cycle() < 2000) {
        const bool have_data = tile < sb.size() && !(tile >= 2 && rng.percent(35));
        uint32_t a = rng.next(), b = rng.next();
        if (have_data) {
            a = b = 0;
            for (int i = 0; i < kN; i++) {
                a |= (sb.tile(tile).beats[beat].a[i] & 0xffu) << (8 * i);
                b |= (sb.tile(tile).beats[beat].b[i] & 0xffu) << (8 * i);
            }
        }
        tb->in_vld = have_data;
        tb->in_last = have_data && beat + 1 == static_cast<int>(sb.tile(tile).beats.size());
        tb->in_a = a;
        tb->in_b = b;
        tb->out_rdy = rng.percent(50);
        tb.settle();

        if (tb->out_vld && tb->out_rdy) {
            int c[kN][kN];
            for (int i = 0; i < kN; i++) {
                for (int j = 0; j < kN; j++) c[i][j] = element(tb->out_c, i * kN + j);
            }
            sb.result(tb.cycle(), c);
        }
        if (tb->in_vld && tb->in_rdy) {
            beat++;
            if (tb->in_last) tile++, beat = 0;
        }
        tb.edge();
    }
    return sb.finish();
}
