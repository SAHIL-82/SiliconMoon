// Round-robin arbiter: the search starts just above the most recent winner.
module rr_arbiter #(
    parameter int unsigned N = 4
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [N-1:0] req,
    output logic [N-1:0] gnt
);
    logic [N-1:0] above;  // positions above the last winner
    logic [N-1:0] pool;

    assign pool = |(req & above) ? (req & above) : req;
    assign gnt  = pool & (~pool + N'(1));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) above <= '0;
        else if (|gnt) above <= ~(gnt | (gnt - N'(1)));
    end
endmodule
