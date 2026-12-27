// Thread masks of one warp, with a single level of divergence. A split runs the taken
// threads first, then the others; the warp reconverges when both paths are done.
module simt_stack #(
    parameter int unsigned NT = 4
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          split,
    input  logic [NT-1:0] taken,
    input  logic          path_done,
    output logic          splittable,  // no split is already open
    output logic [NT-1:0] tmask
);
    logic [NT-1:0] other;  // threads still waiting to run their side

    assign splittable = other == '0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tmask <= '1;
            other <= '0;
        end else if (split) begin
            tmask <= tmask & taken;
            other <= tmask & ~taken;
        end else if (path_done) begin
            tmask <= other != '0 ? other : '1;
            other <= '0;
        end
    end
endmodule
