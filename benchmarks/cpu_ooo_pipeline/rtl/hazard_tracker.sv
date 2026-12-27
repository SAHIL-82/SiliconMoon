// Remembers which register the divide in flight will write, and whether anything has issued since.
module hazard_tracker #(
    parameter int unsigned AW = 5
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             issue,
    input  logic             set,
    input  logic [AW-1:0]    set_rd,
    input  logic             clr,  // written back or cancelled
    output logic [2**AW-1:0] busy,
    output logic             overtaken
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy      <= '0;
            overtaken <= 1'b0;
        end else begin
            if (clr) busy <= '0;
            if (set) busy[set_rd] <= 1'b1;
            overtaken <= issue ? !set : overtaken;
        end
    end
endmodule
