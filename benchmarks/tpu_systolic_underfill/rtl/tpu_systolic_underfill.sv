// N x N output-stationary systolic MAC array with a DMA-fed tile loader. Computes C = A * B
// for A of size N x K and B of size K x N.
//
// Beat k of a tile carries column k of A and row k of B. K is any length from 1 up; `in_last`
// marks the final beat. The DMA may underfill, that is, drop `in_vld` for any number of cycles
// in the middle of a tile. After the last beat the array runs on until the furthest PE has
// seen it, then holds C until the consumer takes it.
module tpu_systolic_underfill #(
    parameter int unsigned N    = 4,
    parameter int unsigned DW   = 8,
    parameter int unsigned ACCW = 24
) (
    input  logic                             clk,
    input  logic                             rst_n,
    // DMA
    input  logic                             in_vld,
    output logic                             in_rdy,
    input  logic                             in_last,
    input  logic [N-1:0][DW-1:0]             in_a,
    input  logic [N-1:0][DW-1:0]             in_b,
    // Result tile, row-major
    output logic                             out_vld,
    input  logic                             out_rdy,
    output logic [N-1:0][N-1:0][ACCW-1:0]    out_c
);
    typedef enum logic [1:0] {
        LOAD,
        DRAIN,
        DONE
    } state_e;

    localparam int unsigned DrainSteps = 2 * N - 2;
    localparam int unsigned CntW       = $clog2(DrainSteps + 1);

    state_e          state;
    logic [CntW-1:0] drain_cnt;
    logic            beat;
    logic            draining;
    logic            step;  // the array moves only when it has a beat to take or is draining
    logic            clr;

    assign in_rdy   = state == LOAD;
    assign beat     = in_vld && in_rdy;
    assign draining = state == DRAIN;
    assign step     = beat || draining;
    assign out_vld  = state == DONE;
    assign clr      = out_vld && out_rdy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= LOAD;
            drain_cnt <= '0;
        end else begin
            case (state)
                LOAD: begin
                    drain_cnt <= '0;
                    if (beat && in_last) state <= DRAIN;
                end
                DRAIN: begin
                    drain_cnt <= drain_cnt + CntW'(1);
                    if (drain_cnt == CntW'(DrainSteps - 1)) state <= DONE;
                end
                default: if (out_rdy) state <= LOAD;
            endcase
        end
    end

    // a_h[i][j] enters PE (i, j) from the left, b_v[i][j] from above.
    logic [N-1:0][N:0][DW-1:0] a_h;
    logic [N:0][N-1:0][DW-1:0] b_v;

    for (genvar i = 0; i < int'(N); i++) begin : g_lane
        skew_lane #(
            .DW   (DW),
            .DEPTH(i)
        ) u_skew_a (
            .clk  (clk),
            .rst_n(rst_n),
            .en   (step),
            .d_i  (beat ? in_a[i] : '0),
            .d_o  (a_h[i][0])
        );
        skew_lane #(
            .DW   (DW),
            .DEPTH(i)
        ) u_skew_b (
            .clk  (clk),
            .rst_n(rst_n),
            .en   (in_rdy || draining),
            .d_i  (beat ? in_b[i] : '0),
            .d_o  (b_v[0][i])
        );
    end

    for (genvar i = 0; i < int'(N); i++) begin : g_row
        for (genvar j = 0; j < int'(N); j++) begin : g_col
            mac_pe #(
                .DW  (DW),
                .ACCW(ACCW)
            ) u_pe (
                .clk  (clk),
                .rst_n(rst_n),
                .clr  (clr),
                .en   (step),
                .a_i  (a_h[i][j]),
                .b_i  (b_v[i][j]),
                .a_o  (a_h[i][j+1]),
                .b_o  (b_v[i+1][j]),
                .acc  (out_c[i][j])
            );
        end
    end

    // Operands leaving the far edges of the array have nowhere left to go.
    logic [N-1:0] unused_edge;
    for (genvar i = 0; i < int'(N); i++) begin : g_edge
        assign unused_edge[i] = ^{a_h[i][N], b_v[N][i]};
    end
endmodule
