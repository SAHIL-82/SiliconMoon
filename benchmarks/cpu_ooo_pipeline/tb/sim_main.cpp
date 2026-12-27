// Runs a program of dependent ALU operations and divides under interrupts. Some come at random,
// others are aimed at the last few cycles of a divide, where cancelling it is hardest.
#include "Vdut.h"
#include "scoreboard.h"
#include "tb.h"

int main(int argc, char** argv) {
    check_usage(argc, argv);
    Scoreboard sb(argv[1]);
    Tb<Vdut> tb(argv[2]);
    Rng rng(0x56);
    bool irq = false;
    int aimed = 0;  // cycles until an aimed interrupt

    while (!sb.done() && tb.cycle() < 30000) {
        if (rng.percent(1) && rng.percent(30)) irq = true;
        if (aimed > 0 && --aimed == 0) irq = true;
        const bool fetched = rng.percent(90);
        tb->irq = irq;
        tb->if_vld = 0;
        tb->if_instr = 0;
        tb.settle();  // the fetch address
        tb->if_vld = fetched && sb.has(tb->if_pc);
        tb->if_instr = sb.fetch(tb->if_pc);
        tb.settle();

        if (tb->trap_vld) {
            sb.trap(tb.cycle(), tb->trap_epc, tb->trap_cancel);
            irq = false;  // the handler clears the source
        } else if (tb->iss_vld) {
            sb.issue(tb.cycle(), tb->if_pc, tb->iss_a, tb->iss_b);
            if ((tb->if_instr >> 25) == 1 && rng.percent(50)) aimed = 30 + rng.next() % 5;
        }
        tb.edge();
    }
    return sb.finish();
}
