// One processing element of an output-stationary systolic array: operands pass through to
// the right and downwards while their products accumulate in place.
module mac_pe #(
    parameter int unsigned DW   = 8,
    parameter int unsigned ACCW = 24
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   clr,
    input  logic                   en,
    input  logic signed [DW-1:0]   a_i,
    input  logic signed [DW-1:0]   b_i,
    output logic signed [DW-1:0]   a_o,
    output logic signed [DW-1:0]   b_o,
    output logic signed [ACCW-1:0] acc
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_o <= '0;
            b_o <= '0;
            acc <= '0;
        end else if (clr) begin
            a_o <= '0;
            b_o <= '0;
            acc <= '0;
        end else if (en) begin
            a_o <= a_i;
            b_o <= b_i;
            acc <= acc + ACCW'(a_i) * ACCW'(b_i);
        end
    end
endmodule
