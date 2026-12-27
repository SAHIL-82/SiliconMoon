// Restoring divider, one quotient bit per cycle. Unsigned, RISC-V DIVU/REMU semantics
// (x / 0 gives an all-ones quotient and remainder x, which falls out of the algorithm).
//
// `op_kill` abandons the operation in progress and leaves the unit idle. As in most
// sequential multiply/divide units, the operand load path is shared with the kill path.
module div_seq #(
    parameter int unsigned W = 32
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         op_vld,
    output logic         op_rdy,
    input  logic         op_kill,
    input  logic [W-1:0] op_a,
    input  logic [W-1:0] op_b,
    output logic         result_vld,
    output logic [W-1:0] result_quot,
    output logic [W-1:0] result_rem
);
    localparam int unsigned CtrW = $clog2(W + 1);

    logic [CtrW-1:0]  ctr;
    logic [2*W-1:0]   accum;  // {partial remainder, unconsumed dividend | quotient so far}
    logic [W-1:0]     divisor;

    logic [W:0] shifted;
    logic       fits;
    logic [W:0] reduced;
    assign shifted = accum[2*W-1:W-1];
    assign fits    = shifted >= {1'b0, divisor};
    assign reduced = fits ? shifted - {1'b0, divisor} : shifted;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctr     <= '0;
            accum   <= '0;
            divisor <= '0;
        end else if (op_kill || (op_vld && op_rdy)) begin
            ctr     <= op_kill ? '0 : CtrW'(W);
            accum   <= {{W{1'b0}}, op_a};
            divisor <= op_b;
        end else if (ctr != '0) begin
            ctr   <= ctr - CtrW'(1);
            accum <= {reduced[W-1:0], accum[W-2:0], fits};
        end
    end

    // The bit shifted out of the partial remainder is always zero once it has been reduced.
    logic unused_msb;
    assign unused_msb = reduced[W];

    assign op_rdy      = ctr == '0;
    assign result_vld  = ctr == '0;
    assign result_quot = accum[W-1:0];
    assign result_rem  = accum[2*W-1:W];
endmodule
