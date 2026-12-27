// Three-stage RISC-V execution slice: fetch/issue, execute, write back.
//
// Instructions issue in order. ADD, SUB and XOR take one cycle; DIVU and REMU go to a sequential
// divider and complete out of order, so younger instructions may overtake them unless the hazard
// tracker finds that they need the register the divide will write. Results are forwarded.
//
// Traps are precise. A pending interrupt stops issue at once. A divide that nothing has overtaken
// is cancelled, and `trap_epc` points at it so that it runs again after the handler; one that has
// been overtaken must finish first. MRET returns from the handler. Any other encoding is a NOP.
//
// The iss_* and trap_* outputs are a trace port for verification.
module cpu_ooo_pipeline #(
    parameter int unsigned W  = 32,  // data width
    parameter int unsigned AW = 5,   // register index width
    parameter int unsigned PW = 32   // program counter width
) (
    input  logic          clk,
    input  logic          rst_n,
    // Fetch: the instruction at `if_pc`, in the same cycle
    output logic [PW-1:0] if_pc,
    input  logic          if_vld,
    input  logic [31:0]   if_instr,
    // Level-sensitive interrupt
    input  logic          irq,
    // Trace port
    output logic          iss_vld,
    output logic [W-1:0]  iss_a,
    output logic [W-1:0]  iss_b,
    output logic          trap_vld,
    output logic          trap_cancel,  // the trap cancelled the divide at trap_epc
    output logic [PW-1:0] trap_epc
);
    localparam logic [31:0] ResetPc = 32'h88;
    localparam logic [31:0] TrapPc  = 32'h00;
    localparam logic [31:0] Mret    = 32'h3020_0073;

    // Issue: decode
    logic [AW-1:0] d_rd, d_rs1, d_rs2;
    logic [9:0]    d_fn;
    logic          d_reg_op, d_alu, d_div, d_mret;
    assign d_rd     = if_instr[7+:AW];
    assign d_rs1    = if_instr[15+:AW];
    assign d_rs2    = if_instr[20+:AW];
    assign d_fn     = {if_instr[31:25], if_instr[14:12]};
    assign d_reg_op = if_instr[6:0] == 7'b0110011 && d_rd != '0;
    assign d_alu    = d_reg_op && (d_fn == 10'h000 || d_fn == 10'h100 || d_fn == 10'h004);
    assign d_div    = d_reg_op && (d_fn == 10'h00d || d_fn == 10'h00f);
    assign d_mret   = if_instr == Mret;

    // Execute and write-back stages
    logic          x_vld, wb_vld;
    logic [AW-1:0] x_rd, wb_rd;
    logic [W-1:0]  x_a, x_b, x_res, wb_data;
    logic          x_sub, x_xor;

    logic [2**AW-1:0][W-1:0] regs;
    logic [PW-1:0]           epc, div_pc;

    // Issue: hazards
    logic [2**AW-1:0] busy;
    logic             overtaken, irq_hold, hazard;
    logic             div_start, div_op_rdy, div_res_vld, div_res_rdy, div_done;
    logic [AW-1:0]    div_res_rd;
    logic [W-1:0]     div_res;
    assign hazard    = busy[d_rs1] || busy[d_rs2] || busy[d_rd];
    // A finished divide gets the write-back port: nothing that also needs it may issue.
    assign iss_vld   = if_vld && !irq_hold
                       && !(d_alu && (hazard || div_res_vld))
                       && !(d_div && (hazard || !div_op_rdy));
    assign div_start = iss_vld && d_div;

    // Issue: operands
    always_comb begin
        iss_a = regs[d_rs1];
        iss_b = regs[d_rs2];
        if (wb_vld && wb_rd == d_rs1) iss_a = wb_data;
        if (wb_vld && wb_rd == d_rs2) iss_b = wb_data;
        if (x_vld && x_rd == d_rs1) iss_a = x_res;
        if (x_vld && x_rd == d_rs2) iss_b = x_res;
    end

    // Fetch
    assign trap_epc = trap_cancel ? div_pc : if_pc;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            if_pc  <= PW'(ResetPc);
            epc    <= '0;
            div_pc <= '0;
        end else if (trap_vld) begin
            if_pc <= PW'(TrapPc);
            epc   <= trap_epc;
        end else if (iss_vld) begin
            if_pc <= d_mret ? epc : if_pc + PW'(4);
            if (d_div) div_pc <= if_pc;
        end
    end

    // Execute
    assign x_res = x_xor ? x_a ^ x_b : x_sub ? x_a - x_b : x_a + x_b;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_vld <= 1'b0;
            x_rd  <= '0;
            x_a   <= '0;
            x_b   <= '0;
            x_sub <= 1'b0;
            x_xor <= 1'b0;
        end else begin
            x_vld <= iss_vld && d_alu;
            x_rd  <= d_rd;
            x_a   <= iss_a;
            x_b   <= iss_b;
            x_sub <= d_fn == 10'h100;
            x_xor <= d_fn == 10'h004;
        end
    end

    // Write back: one port, shared by the ALU and the divider
    assign div_res_rdy = !x_vld;
    assign div_done    = div_res_vld && div_res_rdy && !trap_cancel;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_vld  <= 1'b0;
            wb_rd   <= '0;
            wb_data <= '0;
            regs    <= '0;
        end else begin
            wb_vld  <= x_vld || div_done;
            wb_rd   <= x_vld ? x_rd : div_res_rd;
            wb_data <= x_vld ? x_res : div_res;
            if (wb_vld) regs[wb_rd] <= wb_data;
        end
    end

    div_unit #(
        .W (W),
        .AW(AW)
    ) u_div (
        .clk    (clk),
        .rst_n  (rst_n),
        .op_vld (div_start),
        .op_rdy (div_op_rdy),
        .op_rem (d_fn[1]),
        .op_a   (iss_a),
        .op_b   (iss_b),
        .op_rd  (d_rd),
        .op_kill(trap_cancel),
        .res_vld(div_res_vld),
        .res_rdy(div_res_rdy),
        .res_rd (div_res_rd),
        .res    (div_res)
    );

    hazard_tracker #(
        .AW(AW)
    ) u_hazard (
        .clk      (clk),
        .rst_n    (rst_n),
        .issue    (iss_vld),
        .set      (div_start),
        .set_rd   (d_rd),
        .clr      (div_done || trap_cancel),
        .busy     (busy),
        .overtaken(overtaken)
    );

    irq_ctl u_irq (
        .clk          (clk),
        .rst_n        (rst_n),
        .irq          (irq),
        .mret         (iss_vld && d_mret),
        .div_inflight (!div_op_rdy),
        .div_overtaken(overtaken),
        .hold         (irq_hold),
        .trap         (trap_vld),
        .cancel       (trap_cancel)
    );
endmodule
