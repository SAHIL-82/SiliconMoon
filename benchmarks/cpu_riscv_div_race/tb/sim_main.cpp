// Feeds divides to the execute stage while a level-sensitive interrupt comes and goes. Some
// interrupts are withdrawn before the front end accepts the trap redirect.
#include "Vdut.h"
#include "scoreboard.h"
#include "tb.h"

int main(int argc, char** argv) {
    check_usage(argc, argv);
    Scoreboard sb(argv[1]);
    Tb<Vdut> tb(argv[2]);
    Rng rng(0x56);

    int offered = 0;    // next op to hand to decode
    int executing = -1;  // op now in X
    int irq_cycles = 0;

    while (sb.retired() < sb.size() && tb.cycle() < 5000) {
        // The first ops run undisturbed.
        if (irq_cycles == 0 && sb.retired() >= 8 && rng.percent(3)) irq_cycles = 1 + rng.next() % 3;
        tb->irq = irq_cycles > 0;
        tb->f_jump_rdy = rng.percent(50);
        tb->d_vld = offered < sb.size();
        tb->d_rs1 = offered < sb.size() ? sb.op(offered).rs1 : 0;
        tb->d_rs2 = offered < sb.size() ? sb.op(offered).rs2 : 0;
        tb.settle();

        if (tb->w_vld) {
            sb.retire(tb.cycle(), executing, tb->w_quot, tb->w_rem);
            executing = -1;
        }
        if (tb->trap_enter) {
            irq_cycles = 0;  // the handler clears the source
            if (executing >= 0) offered = executing;  // flushed, so fetched again on return
            executing = -1;
        } else if (irq_cycles > 0) {
            irq_cycles--;
        }
        if (tb->d_vld && tb->d_rdy) executing = offered++;
        tb.edge();
    }
    return sb.finish();
}
