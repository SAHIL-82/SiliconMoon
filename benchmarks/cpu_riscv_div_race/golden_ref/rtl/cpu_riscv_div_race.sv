// Execute stage of a small in-order RISC-V core, reduced to DIVU/REMU and trap entry.
//
// An instruction waits in X while the sequential divider runs. A pending interrupt kills the
// divider at once, but the trap is only entered when the front end can take the redirect
// (`f_jump_rdy`); until then X stalls. Taking the trap flushes X, and the instruction is
// fetched again after the handler. Interrupts are level-sensitive and may be withdrawn
// before the trap is entered, in which case execution simply carries on.
module cpu_riscv_div_race #(
    parameter int unsigned W = 32
) (
    input  logic         clk,
    input  logic         rst_n,
    // Decode to execute
    input  logic         d_vld,
    output logic         d_rdy,
    input  logic [W-1:0] d_rs1,
    input  logic [W-1:0] d_rs2,
    // Traps
    input  logic         irq,
    input  logic         f_jump_rdy,
    output logic         trap_enter,
    // Writeback
    output logic         w_vld,
    output logic [W-1:0] w_quot,
    output logic [W-1:0] w_rem
);
    logic         x_vld;
    logic [W-1:0] x_rs1;
    logic [W-1:0] x_rs2;
    logic         x_stall;

    logic div_op_vld;
    logic div_op_rdy;
    logic div_kill;
    logic div_posted;  // the divider has accepted the instruction now in X
    logic div_result_vld;

    assign trap_enter = irq && f_jump_rdy;
    assign div_kill   = irq;
    assign div_op_vld = x_vld && !div_posted && !div_kill;

    assign w_vld   = x_vld && div_posted && div_result_vld && !irq;
    assign x_stall = x_vld && !w_vld && !trap_enter;
    assign d_rdy   = !x_stall && !irq;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_vld <= 1'b0;
            x_rs1 <= '0;
            x_rs2 <= '0;
        end else if (d_vld && d_rdy) begin
            x_vld <= 1'b1;
            x_rs1 <= d_rs1;
            x_rs2 <= d_rs2;
        end else if (!x_stall) begin
            x_vld <= 1'b0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) div_posted <= 1'b0;
        else div_posted <= (div_posted || (div_op_vld && div_op_rdy)) && x_stall && !div_kill;
    end

    div_seq #(
        .W(W)
    ) u_div (
        .clk        (clk),
        .rst_n      (rst_n),
        .op_vld     (div_op_vld),
        .op_rdy     (div_op_rdy),
        .op_kill    (div_kill),
        .op_a       (x_rs1),
        .op_b       (x_rs2),
        .result_vld (div_result_vld),
        .result_quot(w_quot),
        .result_rem (w_rem)
    );
endmodule
