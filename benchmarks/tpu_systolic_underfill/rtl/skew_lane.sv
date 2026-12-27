// Delays one lane of a beat by DEPTH steps, so that it meets the operands crossing the array
// from the other side. DEPTH 0 is a wire.
module skew_lane #(
    parameter int unsigned DW    = 8,
    parameter int unsigned DEPTH = 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          en,
    input  logic [DW-1:0] d_i,
    output logic [DW-1:0] d_o
);
    if (DEPTH == 0) begin : g_wire
        logic unused_ctl;
        assign unused_ctl = clk ^ rst_n ^ en;
        assign d_o = d_i;
    end else begin : g_pipe
        logic [DEPTH*DW-1:0] pipe;  // newest entry in the low bits
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) pipe <= '0;
            else if (en) pipe <= (DEPTH * DW)'({pipe, d_i});
        end
        assign d_o = pipe[DEPTH*DW-1-:DW];
    end
endmodule
