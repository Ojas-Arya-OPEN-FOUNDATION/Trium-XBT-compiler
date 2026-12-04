// =============================================================================
// File: verification/chipyard/riscv_xbt_rocc_adapter.sv
// Description: Standard RISC-V Rocket Custom Coprocessor (RoCC) SystemVerilog
//              Adapter for Chipyard SoC Integration.
//
// Complies with the UC Berkeley Chipyard / Rocket-Chip RoCC interface:
//   - Non-blocking decoupled command channel (rocc_cmd_valid, rocc_cmd_ready)
//   - Decoupled response channel (rocc_resp_valid, rocc_resp_ready)
//   - Direct pipeline link to riscv_xbt_alu and xbt_regfile32x128
// =============================================================================

`default_nettype none

module riscv_xbt_rocc_adapter #(
    parameter bit USE_BRENT_KUNG=1'b1,
    parameter bit ROCC_TRANSPORT=1'b0
) (
    input  logic        clk,
    input  logic        rst_n,

    // RoCC Command Interface (from Rocket Core)
    input  logic        rocc_cmd_valid,
    output logic        rocc_cmd_ready,
    input  logic [6:0]  rocc_cmd_inst_opcode,
    input  logic [4:0]  rocc_cmd_inst_rd,
    input  logic [4:0]  rocc_cmd_inst_rs1,
    input  logic [4:0]  rocc_cmd_inst_rs2,
    input  logic [2:0]  rocc_cmd_inst_funct3,
    input  logic [6:0]  rocc_cmd_inst_funct7,
    input  logic        rocc_cmd_inst_xd,
    input  logic        rocc_cmd_inst_xs1,
    input  logic        rocc_cmd_inst_xs2,
    input  logic [63:0] rocc_cmd_rs1_data,
    input  logic [63:0] rocc_cmd_rs2_data,

    // RoCC Response Interface (to Rocket Core)
    output logic        rocc_resp_valid,
    input  logic        rocc_resp_ready,
    output logic [4:0]  rocc_resp_rd,
    output logic [63:0] rocc_resp_data,

    // Status Signals
    output logic        rocc_busy,
    output logic        rocc_interrupt
);

    // Wires to internal Xbt ALU
    logic [63:0] alu_rd_p, alu_rd_n, alu_rd_aux_p, alu_rd_aux_n;
    logic signed [63:0] alu_rd_scalar;
    logic alu_valid;

    // Register File wires
    logic [63:0] rf_rs1_p, rf_rs1_n, rf_rs2_p, rf_rs2_n;
    logic [63:0] rf_rd_p_in, rf_rd_n_in;
    logic [11:0] alu_imm12;
    logic        is_scalar_res;
    logic        rf_we;
    logic response_pending;
    logic [4:0] response_rd;
    logic [63:0] response_data;
    logic command_error;
    // Rocket funct3 contains xd/xs1/xs2, so raw XBT funct3 cannot also
    // encode the operation. Transport mode uses rs2_data[9:0]={funct7,funct3}
    // with an outer custom-0/funct3=111/funct7=0 command.
    wire [2:0] xbt_funct3=ROCC_TRANSPORT?rocc_cmd_rs2_data[2:0]:rocc_cmd_inst_funct3;
    wire [6:0] xbt_funct7=ROCC_TRANSPORT?rocc_cmd_rs2_data[9:3]:rocc_cmd_inst_funct7;
    wire envelope_valid=!ROCC_TRANSPORT || (rocc_cmd_inst_funct3==7 && rocc_cmd_inst_funct7==0 &&
                         rocc_cmd_inst_xd && rocc_cmd_inst_xs1 && rocc_cmd_inst_xs2 && rocc_cmd_rs2_data[63:10]==0);
    wire accepted=rocc_cmd_valid && rocc_cmd_ready;
    // This single-destination adapter cannot commit auxiliary carry rails.
    wire supported=envelope_valid && alu_valid && xbt_funct3!=3'b000 &&
                   xbt_funct3!=3'b101 &&
                   !(xbt_funct3==3'b110 && xbt_funct7==0);

    // Shadow bank for tr[rd] read port (used by CSAMAC, BTFA, CMOVZ/P/N)
    logic [63:0] rd_shadow_p [0:31];
    logic [63:0] rd_shadow_n [0:31];

    assign alu_imm12     = {xbt_funct7, rocc_cmd_inst_rs2};
    assign is_scalar_res = (xbt_funct3 == 3'b010) ||
                           (xbt_funct3 == 3'b110 && xbt_funct7 == 7'h02);

    // Gate register file writes so scalar-result ops (DOT64, PACK243) never clobber tr[rd]
    assign rf_we = accepted && supported &&
                   (rocc_cmd_inst_rd != 5'd0) &&
                   !is_scalar_res;

    assign rf_rd_p_in = (rocc_cmd_inst_rd == 5'd0) ? 64'd0 : rd_shadow_p[rocc_cmd_inst_rd];
    assign rf_rd_n_in = (rocc_cmd_inst_rd == 5'd0) ? 64'd0 : rd_shadow_n[rocc_cmd_inst_rd];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int r = 0; r < 32; r++) begin
                rd_shadow_p[r] <= 64'd0;
                rd_shadow_n[r] <= 64'd0;
            end
        end else if (rf_we) begin
            rd_shadow_p[rocc_cmd_inst_rd] <= alu_rd_p;
            rd_shadow_n[rocc_cmd_inst_rd] <= alu_rd_n;
        end
    end

    // Instantiate 32x128 Dual-Rail Register File
    xbt_regfile32x128 u_regfile (
        .clk      (clk),
        .rst_n    (rst_n),
        .rs1_addr (rocc_cmd_inst_rs1),
        .rs1_neg  (1'b0),
        .rs1_p    (rf_rs1_p),
        .rs1_n    (rf_rs1_n),
        .rs2_addr (rocc_cmd_inst_rs2),
        .rs2_neg  (1'b0),
        .rs2_p    (rf_rs2_p),
        .rs2_n    (rf_rs2_n),
        .we       (rf_we),
        .rd_addr  (rocc_cmd_inst_rd),
        .rd_p     (alu_rd_p),
        .rd_n     (alu_rd_n)
    );

    // Instantiate Top-Level Xbt Execution Unit
    riscv_xbt_alu #(.USE_BRENT_KUNG(USE_BRENT_KUNG)) u_alu (
        .opcode     (rocc_cmd_inst_opcode),
        .funct3     (xbt_funct3),
        .funct7     (xbt_funct7),
        .rs1_p      (rf_rs1_p),
        .rs1_n      (rf_rs1_n),
        .rs2_p      (rf_rs2_p),
        .rs2_n      (rf_rs2_n),
        .rd_p_in    (rf_rd_p_in),
        .rd_n_in    (rf_rd_n_in),
        .rs1_scalar (rocc_cmd_rs1_data),
        .imm12      (alu_imm12),
        .rd_p       (alu_rd_p),
        .rd_n       (alu_rd_n),
        .rd_aux_p   (alu_rd_aux_p),
        .rd_aux_n   (alu_rd_aux_n),
        .rd_scalar  (alu_rd_scalar),
        .valid_out  (alu_valid)
    );

    // One-entry response buffer: accepted commands never depend on the
    // producer holding its operands after acceptance. Responses remain stable
    // through backpressure. Reset cancels pending work.
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            response_pending<=0;response_rd<=0;response_data<=0;command_error<=0;
        end else begin
            if(response_pending && rocc_resp_ready) response_pending<=0;
            if(accepted) begin
                if(!supported) command_error<=1;
                if(rocc_cmd_inst_xd) begin
                    response_pending<=1;response_rd<=rocc_cmd_inst_rd;
                    response_data<=supported?(is_scalar_res?alu_rd_scalar:alu_rd_p):64'd0;
                end
            end
        end
    end
    always_comb begin
        rocc_cmd_ready  = rst_n && (!response_pending || rocc_resp_ready);
        rocc_resp_valid = rst_n && response_pending;
        rocc_resp_rd    = response_rd;
        rocc_resp_data  = response_data;
        rocc_busy       = response_pending;
        rocc_interrupt  = command_error;
    end

endmodule

`default_nettype wire
