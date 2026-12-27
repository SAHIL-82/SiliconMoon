// Decides when a pending interrupt becomes a trap. Interrupts are masked from the trap to MRET.
module irq_ctl (
    input  logic clk,
    input  logic rst_n,
    input  logic irq,
    input  logic mret,
    input  logic div_inflight,
    input  logic div_overtaken,
    output logic hold,    // issue nothing
    output logic trap,
    output logic cancel   // the trap also cancels the divide in flight
);
    logic enabled;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) enabled <= 1'b1;
        else if (trap) enabled <= 1'b0;
        else if (mret) enabled <= 1'b1;
    end

    assign hold   = irq && enabled;
    assign trap   = hold && !(div_inflight && div_overtaken);
    assign cancel = trap && div_inflight;
endmodule
