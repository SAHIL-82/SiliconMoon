// Memory-issue scheduler of a 4-warp SIMT core.
//
// Every credit reserves one entry in the memory unit, and a memory op needs one per active
// thread. A warp that wins arbitration takes its credits and moves to the issue stage. There,
// one cycle later, the branch unit may report that the op sat behind a divergent branch. The
// op is then squashed and the warp replays it with its new thread mask. Credits come back when
// memory responds, or when the op that held them is squashed and never reaches memory.
module gpu_warp_arbiter_deadlock #(
    parameter int unsigned NW      = 4,  // warps
    parameter int unsigned NT      = 4,  // threads per warp
    parameter int unsigned CREDITS = 10,
    localparam int unsigned WarpW  = $clog2(NW),
    localparam int unsigned CountW = $clog2(NT + 1),
    localparam int unsigned CredW  = $clog2(CREDITS + 1)
) (
    input  logic              clk,
    input  logic              rst_n,
    // Instruction buffers: a memory op is at the head of this warp's buffer
    input  logic [NW-1:0]     warp_req,
    output logic [NW-1:0]     warp_gnt,
    // Branch unit, about the op now in the issue stage
    input  logic              br_vld,
    input  logic [NT-1:0]     br_taken,
    input  logic [NW-1:0]     path_done,
    output logic              squash,
    // Memory unit
    output logic              mem_vld,
    output logic [WarpW-1:0]  mem_warp,
    output logic [NT-1:0]     mem_tmask,
    input  logic              rsp_vld,
    input  logic [CountW-1:0] rsp_threads  // threads of the op that completed
);
    logic [CredW-1:0] credits;
    logic [CredW-1:0] credits_d;

    logic             iss_vld;
    logic [WarpW-1:0] iss_warp;
    logic [NT-1:0]    iss_tmask;
    logic [WarpW-1:0] gnt_idx;
    logic [NT-1:0]    gnt_tmask;

    logic [NW-1:0]         splittable;
    logic [NW-1:0]         affordable;
    logic [NW-1:0][NT-1:0] tmask;

    always_comb begin
        for (int unsigned w = 0; w < NW; w++) begin
            affordable[w] = credits >= CredW'($countones(tmask[w]));
        end
    end

    rr_arbiter #(
        .N(NW)
    ) u_arb (
        .clk  (clk),
        .rst_n(rst_n),
        .req  (warp_req & affordable),
        .gnt  (warp_gnt)
    );

    always_comb begin
        gnt_idx = '0;
        for (int unsigned w = 0; w < NW; w++) begin
            if (warp_gnt[w]) gnt_idx = WarpW'(w);
        end
    end
    assign gnt_tmask = tmask[gnt_idx];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            iss_vld   <= 1'b0;
            iss_warp  <= '0;
            iss_tmask <= '0;
        end else begin
            iss_vld <= |warp_gnt;
            if (|warp_gnt) begin
                iss_warp  <= gnt_idx;
                iss_tmask <= gnt_tmask;
            end
        end
    end

    // Only a branch that sends threads both ways diverges.
    assign squash = iss_vld && br_vld && splittable[iss_warp]
                    && |(iss_tmask & br_taken) && |(iss_tmask & ~br_taken);

    assign mem_vld   = iss_vld && !squash;
    assign mem_warp  = iss_warp;
    assign mem_tmask = iss_tmask;

    always_comb begin
        credits_d = credits;
        if (|warp_gnt) credits_d = credits_d - CredW'($countones(gnt_tmask));
        if (rsp_vld) credits_d = credits_d + CredW'(rsp_threads);
        else if (squash) credits_d = credits_d + CredW'($countones(iss_tmask));
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) credits <= CredW'(CREDITS);
        else credits <= credits_d;
    end

    for (genvar w = 0; w < int'(NW); w++) begin : g_warp
        simt_stack #(
            .NT(NT)
        ) u_simt (
            .clk       (clk),
            .rst_n     (rst_n),
            .split     (squash && iss_warp == WarpW'(w)),
            .taken     (br_taken),
            .path_done (path_done[w]),
            .splittable(splittable[w]),
            .tmask     (tmask[w])
        );
    end
endmodule
