// Restoring divider, one quotient bit per cycle. Unsigned, RISC-V DIVU/REMU semantics
// (x / 0 gives an all-ones quotient and remainder x, which falls out of the algorithm).
//
// The unit holds one operation. Its result waits until `res_rdy` takes it. `op_kill` abandons
// the operation, whatever stage it is in. It must not come with a new operation.
module div_unit #(
    parameter int unsigned W  = 32,
    parameter int unsigned AW = 5
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          op_vld,
    output logic          op_rdy,
    input  logic          op_rem,
    input  logic [W-1:0]  op_a,
    input  logic [W-1:0]  op_b,
    input  logic [AW-1:0] op_rd,
    input  logic          op_kill,
    output logic          res_vld,
    input  logic          res_rdy,
    output logic [AW-1:0] res_rd,
    output logic [W-1:0]  res
);
    localparam int unsigned CtrW = $clog2(W + 1);

    logic [CtrW-1:0] ctr;
    logic            done;
    logic            is_rem;
    logic [2*W-1:0]  accum;  // {partial remainder, unconsumed dividend | quotient so far}
    logic [W-1:0]    divisor;

    logic [W:0] shifted;
    logic       fits;
    logic [W:0] reduced;
    assign shifted = accum[2*W-1:W-1];
    assign fits    = shifted >= {1'b0, divisor};
    assign reduced = fits ? shifted - {1'b0, divisor} : shifted;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctr     <= '0;
            done    <= 1'b0;
            is_rem  <= 1'b0;
            accum   <= '0;
            divisor <= '0;
            res_rd  <= '0;
        end else if (op_vld && op_rdy) begin
            ctr     <= CtrW'(W);
            is_rem  <= op_rem;
            accum   <= {{W{1'b0}}, op_a};
            divisor <= op_b;
            res_rd  <= op_rd;
        end else begin
            ctr  <= (op_kill || ctr == '0) ? '0 : ctr - CtrW'(1);
            done <= (ctr == CtrW'(1) || (done && !res_rdy)) && !op_kill;
            if (ctr != '0) accum <= {reduced[W-1:0], accum[W-2:0], fits};
        end
    end

    // The bit shifted out of the partial remainder is always zero once it has been reduced.
    logic unused_msb;
    assign unused_msb = reduced[W];

    assign op_rdy  = ctr == '0 && !done;
    assign res_vld = done;
    assign res     = is_rem ? accum[2*W-1:W] : accum[W-1:0];
endmodule
