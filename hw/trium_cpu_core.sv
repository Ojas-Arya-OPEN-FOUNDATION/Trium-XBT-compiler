// =============================================================================
// File: hw/trium_cpu_core.sv
// Description: Synthesizable IEEE 1800-2017 SystemVerilog 5-Stage Pipelined
//              Standalone Balanced-Ternary Processor Core ("Trium-XBT").
//
// Architecture:
//   - Word Width: 64 Trits represented via Planar Dual-Rail (P, N)
//   - Pipeline Stages: IF (Fetch), ID (Decode/RF), EX (ALU/Branch), MEM (LSU), WB
//   - Register File: 32 architectural registers (tr0..tr31 x 128-bit dual-rail)
//     * tr0: Hardwired zero (P=0, N=0)
//     * tr1 (ra): Return address
//     * tr2 (sp): Stack pointer
//     * tr8 (fp): Frame pointer
//     * tr10..tr17 (a0..a7): Arguments / return registers
//   - Hazard Unit: Full data forwarding (EX/MEM, MEM/WB) & load-use stall interlock
//   - ALU Engine: Integrates Kogge-Stone 64-trit CLA, Planar Dot-Product (xbt.dot64),
//     and 1-cycle 3-way ternary branch evaluator (<=>)
//   - Memory profile: aligned 128-bit rail cells at four-byte logical addresses
//   - See specs/track2-cpu-v1.json for the supported instruction/memory contract.
// =============================================================================

`timescale 1ns/1ps
`default_nettype none

// -----------------------------------------------------------------------------
// 1. Dual-Rail Balanced Ternary Register File (32 x 128-bit)
//    Each register stores 64 positive rails (P) and 64 negative rails (N).
//    Zero invariant: tr0 is hardwired to P=0, N=0.
// -----------------------------------------------------------------------------
module trium_regfile32x128 (
    input  logic         clk,
    input  logic         rst_n,
    // Read Port 1
    input  logic [4:0]   raddr1,
    output logic [63:0]  rdata1_p,
    output logic [63:0]  rdata1_n,
    // Read Port 2
    input  logic [4:0]   raddr2,
    output logic [63:0]  rdata2_p,
    output logic [63:0]  rdata2_n,
    // Write Port
    input  logic         wen,
    input  logic [4:0]   waddr,
    input  logic [63:0]  wdata_p,
    input  logic [63:0]  wdata_n,
    output wire [63:0] old_p,old_n
);
    // 32 registers of 64-trits (stored as two 64-bit vectors)
    logic [63:0] rf_p [31:0];
    logic [63:0] rf_n [31:0];
    assign old_p=(waddr==0)?64'd0:rf_p[waddr];
    assign old_n=(waddr==0)?64'd0:rf_n[waddr];

    // Asynchronous read with tr0 hardwired to zero
    assign rdata1_p = (raddr1 == 5'd0) ? 64'd0 :
                      (wen && (waddr == raddr1)) ? wdata_p : rf_p[raddr1];
    assign rdata1_n = (raddr1 == 5'd0) ? 64'd0 :
                      (wen && (waddr == raddr1)) ? wdata_n : rf_n[raddr1];

    assign rdata2_p = (raddr2 == 5'd0) ? 64'd0 :
                      (wen && (waddr == raddr2)) ? wdata_p : rf_p[raddr2];
    assign rdata2_n = (raddr2 == 5'd0) ? 64'd0 :
                      (wen && (waddr == raddr2)) ? wdata_n : rf_n[raddr2];

    // Synchronous write
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 32; i++) begin
                rf_p[i] <= 64'd0;
                rf_n[i] <= 64'd0;
            end
        end else if (wen && (waddr != 5'd0)) begin
            rf_p[waddr] <= wdata_p;
            rf_n[waddr] <= wdata_n;
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 2. 1-Cycle 3-Way Balanced-Ternary Branch & Comparison Evaluator
//    Computes sign(A - B) in {-1, 0, +1} in a single cycle.
// -----------------------------------------------------------------------------
module trium_branch_unit (
    input  logic [63:0] op_a_p,
    input  logic [63:0] op_a_n,
    input  logic [63:0] op_b_p,
    input  logic [63:0] op_b_n,
    input  logic [2:0]  branch_type, // 000: BEQ, 001: BNE, 100: BLT, 101: BGE
    output logic        branch_taken,
    output logic [1:0]  sign_out     // 2'b01: +1 (A>B), 2'b10: -1 (A<B), 2'b00: 0 (A==B)
);
    // Check bit-exact equality across all 64 dual-rail pairs
    logic eq;
    assign eq = (op_a_p == op_b_p) && (op_a_n == op_b_n);

    // Lexicographical sign determination for highest differing trit lane
    logic a_gt_b;
    logic a_lt_b;

    // Six levels choose the highest differing trit, replacing a 64-lane
    // priority chain. 00=equal, 01=greater, 10=less.
    wire [1:0] compare_tree[1:127] /*verilator split_var*/;
    genvar lane,node;
    generate for(lane=0;lane<64;lane=lane+1) begin: compare_leaf
        assign compare_tree[64+lane]=(op_a_p[lane]==op_b_p[lane] && op_a_n[lane]==op_b_n[lane])?2'b00:
            ((op_a_p[lane] && !op_b_p[lane]) || (!op_a_n[lane] && op_b_n[lane]))?2'b01:2'b10;
    end
    for(node=1;node<64;node=node+1) begin: compare_reduce
        assign compare_tree[node]=(compare_tree[2*node+1]!=0)?compare_tree[2*node+1]:compare_tree[2*node];
    end endgenerate
    assign a_gt_b=compare_tree[1]==2'b01;
    assign a_lt_b=compare_tree[1]==2'b10;

    always_comb begin
        if (eq) begin
            sign_out = 2'b00; // 0
        end else if (a_gt_b) begin
            sign_out = 2'b01; // +1
        end else begin
            sign_out = 2'b10; // -1
        end
    end

    always_comb begin
        case (branch_type)
            3'b000:  branch_taken = eq;              // beq
            3'b001:  branch_taken = !eq;             // bne
            3'b100:  branch_taken = a_lt_b;          // blt (A < B)
            3'b101:  branch_taken = !a_lt_b;         // bge (A >= B)
            default: branch_taken = 1'b0;
        endcase
    end
endmodule

// -----------------------------------------------------------------------------
// 3. Hazard & Forwarding Unit
// -----------------------------------------------------------------------------
module trium_hazard_unit (
    input  logic [4:0] id_rs1,
    input  logic [4:0] id_rs2,
    input  logic [4:0] ex_rd,
    input  logic       ex_mem_read,
    input  logic       branch_taken,
    output logic       stall_if,
    output logic       stall_id,
    output logic       flush_ex,
    output logic       flush_id
);
    // Load-use stall condition
    logic load_use_hazard;
    assign load_use_hazard = ex_mem_read && (ex_rd != 5'd0) &&
                            ((ex_rd == id_rs1) || (ex_rd == id_rs2));

    assign stall_if  = load_use_hazard;
    assign stall_id  = load_use_hazard;
    assign flush_ex  = load_use_hazard || branch_taken;
    assign flush_id  = branch_taken;
endmodule

module trium_forwarding_unit (
    input  logic [4:0] ex_rs1,
    input  logic [4:0] ex_rs2,
    input  logic [4:0] mem_rd,
    input  logic       mem_reg_write,
    input  logic [4:0] wb_rd,
    input  logic       wb_reg_write,
    output logic [1:0] forward_a, // 00: ID/EX, 10: MEM forward, 01: WB forward
    output logic [1:0] forward_b
);
    always_comb begin
        // Forward A
        if (mem_reg_write && (mem_rd != 5'd0) && (mem_rd == ex_rs1)) begin
            forward_a = 2'b10;
        end else if (wb_reg_write && (wb_rd != 5'd0) && (wb_rd == ex_rs1)) begin
            forward_a = 2'b01;
        end else begin
            forward_a = 2'b00;
        end

        // Forward B
        if (mem_reg_write && (mem_rd != 5'd0) && (mem_rd == ex_rs2)) begin
            forward_b = 2'b10;
        end else if (wb_reg_write && (wb_rd != 5'd0) && (wb_rd == ex_rs2)) begin
            forward_b = 2'b01;
        end else begin
            forward_b = 2'b00;
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 4. Standalone 5-Stage Trium-XBT CPU Core (Top Level)
// -----------------------------------------------------------------------------
module trium_cpu_core #(
    parameter bit WAIT_STATES = 1'b0,
    parameter bit USE_BRENT_KUNG = 1'b1
) (
    input wire clk,rst_n,
    output wire [31:0] imem_addr,
    input wire [31:0] imem_rdata,
    output wire imem_req,
    input wire imem_ready,
    output wire [31:0] dmem_addr,
    output wire [63:0] dmem_wdata_p,dmem_wdata_n,
    input wire [63:0] dmem_rdata_p,dmem_rdata_n,
    output wire dmem_we,dmem_req,
    input wire dmem_ready,
    output logic [63:0] cycle_count,instret_count,tritflip_count,
    output logic trap,
    output logic [3:0] trap_cause,
    output wire trace_valid,trace_trap,trace_wen,
    output wire [31:0] trace_pc,trace_insn,
    output wire [4:0] trace_rd,
    output wire [63:0] trace_p,trace_n
);
    // Binary immediates/PCs must be converted, never copied into a rail.
    function automatic [127:0] encode32(input [31:0] bits,input signed_input);
        reg signed [33:0] v,weight,threshold;
        reg [63:0] p,n;
        integer i;
        begin
            v=signed_input ? {{2{bits[31]}},bits} : {2'b00,bits};
            p=0;n=0;
            // Balanced radix conversion by constant thresholds. This avoids
            // synthesizing chains of signed remainder/division circuits.
            weight=34'sd3486784401; // 3**20, enough for every unsigned 32-bit value
            for(i=20;i>=0;i=i-1) begin
                threshold=weight/2;
                if(v>threshold) begin p[i]=1;v=v-weight;end
                else if(v< -threshold) begin n[i]=1;v=v+weight;end
                weight=weight/3;
            end
            encode32={p,n};
        end
    endfunction
    function automatic signed [33:0] decode_address(input [63:0] p,n);
        reg signed [33:0] v;
        integer i;
        begin
            v=0;
            for(i=20;i>=0;i=i-1) v=(v<<<1)+v+(p[i]?34'sd1:34'sd0)-(n[i]?34'sd1:34'sd0);
            decode_address=v;
        end
    endfunction
    logic [31:0] pc_reg,id_pc,id_inst,ex_pc,ex_inst,mem_pc,mem_inst,wb_pc,wb_inst;
    logic id_valid,ex_valid,mem_valid,wb_valid,fault_pending;
    wire [4:0] id_rs1=id_inst[19:15],id_rs2=id_inst[24:20],id_rd=id_inst[11:7];
    wire [6:0] opcode=id_inst[6:0],funct7=id_inst[31:25];
    wire [2:0] funct3=id_inst[14:12];
    logic [31:0] id_imm;
    logic id_write,id_load,id_store,id_branch,id_jump,id_jalr,id_immop,id_dot,id_sub,id_neg;
    logic id_use1,id_use2,id_illegal,id_halt;
    always_comb begin
        id_imm=0;id_write=0;id_load=0;id_store=0;id_branch=0;id_jump=0;id_jalr=0;
        id_immop=0;id_dot=0;id_sub=0;id_neg=0;id_use1=0;id_use2=0;id_illegal=0;id_halt=0;
        case(opcode)
          7'h33: begin
            id_use1=1;id_use2=1;id_write=1;
            id_sub=(funct7==7'h20);
            id_illegal=(funct3!=0 || (funct7!=0 && funct7!=7'h20));
          end
          7'h13: begin
            id_use1=1;id_write=1;id_immop=1;
            id_imm={{20{id_inst[31]}},id_inst[31:20]};id_illegal=(funct3!=0);
          end
          7'h03: begin
            id_use1=1;id_write=1;id_load=1;id_immop=1;
            id_imm={{20{id_inst[31]}},id_inst[31:20]};id_illegal=(funct3!=2);
          end
          7'h23: begin
            id_use1=1;id_use2=1;id_store=1;id_immop=1;
            id_imm={{20{id_inst[31]}},id_inst[31:25],id_inst[11:7]};id_illegal=(funct3!=2);
          end
          7'h63: begin
            id_use1=1;id_use2=1;id_branch=1;
            id_imm={{19{id_inst[31]}},id_inst[31],id_inst[7],id_inst[30:25],id_inst[11:8],1'b0};
            id_illegal=!(funct3==0 || funct3==1 || funct3==4 || funct3==5);
          end
          7'h6f: begin
            id_write=1;id_jump=1;
            id_imm={{11{id_inst[31]}},id_inst[31],id_inst[19:12],id_inst[20],id_inst[30:21],1'b0};
          end
          7'h67: begin
            id_use1=1;id_write=1;id_jump=1;id_jalr=1;id_immop=1;
            id_imm={{20{id_inst[31]}},id_inst[31:20]};id_illegal=(funct3!=0);
          end
          7'h0b: begin
            id_use1=1;id_write=1;
            case(funct3)
              3'd1: begin id_use2=1;id_illegal=(funct7!=0);end // KSADD
              3'd2: begin id_use2=1;id_dot=1;id_illegal=(funct7!=0);end
              3'd4: begin id_neg=1;id_illegal=(funct7!=0);end
              default:id_illegal=1;
            endcase
          end
          7'h73: begin id_halt=(id_inst==32'h00100073);id_illegal=!id_halt;end
          default:id_illegal=1;
        endcase
    end
    wire [63:0] id_p1,id_n1,id_p2,id_n2;
    logic [4:0] ex_rs1,ex_rs2,ex_rd,mem_rd,wb_rd;
    logic [63:0] ex_p1,ex_n1,ex_p2,ex_n2,mem_p,mem_n,mem_sp,mem_sn,wb_p,wb_n;
    logic [31:0] ex_imm,mem_addr;
    logic [2:0] ex_funct3;
    logic ex_write,ex_load,ex_store,ex_branch,ex_jump,ex_jalr,ex_immop,ex_dot,ex_sub,ex_neg;
    logic ex_use1,ex_use2,ex_illegal,ex_halt,mem_write,mem_load,mem_store,wb_write;
    logic [3:0] mem_fault,wb_fault;
    wire wb_wen=wb_valid && wb_write && wb_fault==0 && !trap;
    wire [63:0] prev_destination_p,prev_destination_n;
    trium_regfile32x128 rf_inst(clk,rst_n,id_rs1,id_p1,id_n1,id_rs2,id_p2,id_n2,
                                wb_wen,wb_rd,wb_p,wb_n,prev_destination_p,prev_destination_n);
    wire memory_wait=mem_valid && (mem_load || mem_store) && WAIT_STATES && !dmem_ready;
    wire load_hazard=ex_valid && ex_load && ex_rd!=0 && id_valid &&
                         ((id_use1 && id_rs1==ex_rd)||(id_use2 && id_rs2==ex_rd));
    wire fetch_ready=!WAIT_STATES || imem_ready;
    wire [63:0] a_p=(mem_valid && mem_write && !mem_load && mem_fault==0 && mem_rd!=0 && mem_rd==ex_rs1)?mem_p:
                   (wb_wen && wb_rd!=0 && wb_rd==ex_rs1)?wb_p:ex_p1;
    wire [63:0] a_n=(mem_valid && mem_write && !mem_load && mem_fault==0 && mem_rd!=0 && mem_rd==ex_rs1)?mem_n:
                   (wb_wen && wb_rd!=0 && wb_rd==ex_rs1)?wb_n:ex_n1;
    wire [63:0] b_p=(mem_valid && mem_write && !mem_load && mem_fault==0 && mem_rd!=0 && mem_rd==ex_rs2)?mem_p:
                   (wb_wen && wb_rd!=0 && wb_rd==ex_rs2)?wb_p:ex_p2;
    wire [63:0] b_n=(mem_valid && mem_write && !mem_load && mem_fault==0 && mem_rd!=0 && mem_rd==ex_rs2)?mem_n:
                   (wb_wen && wb_rd!=0 && wb_rd==ex_rs2)?wb_n:ex_n2;
    wire [127:0] imm_rails=encode32(ex_imm,1'b1);
    wire [63:0] rhs_p=ex_immop?imm_rails[127:64]:b_p;
    wire [63:0] rhs_n=ex_immop?imm_rails[63:0]:b_n;
    wire [63:0] sum_p,sum_n;
    wire cout_p,cout_n;
    generate if(USE_BRENT_KUNG) begin: bk
        xbt_brent_kung_adder64 add(a_p,a_n,ex_sub?rhs_n:rhs_p,ex_sub?rhs_p:rhs_n,
                                  1'b0,1'b0,sum_p,sum_n,cout_p,cout_n);
    end else begin: ks
        xbt_kogge_stone_adder64_v2 add(a_p,a_n,ex_sub?rhs_n:rhs_p,ex_sub?rhs_p:rhs_n,
                                      1'b0,1'b0,sum_p,sum_n,cout_p,cout_n);
    end endgenerate
    wire signed [63:0] dot;
    wire [63:0] dot_p,dot_n;
    xbt_planar_dot64 dot_inst(a_p,a_n,b_p,b_n,dot);
    xbt_base243_decoder dot_encode(dot[7:0]+8'd121,dot_p,dot_n);
    wire branch_condition;
    wire [1:0] branch_sign;
    trium_branch_unit branch_unit(a_p,a_n,b_p,b_n,ex_funct3,branch_condition,branch_sign);
    wire signed [33:0] address_value=decode_address(sum_p,sum_n);
    // Any nonzero trit above lane 20 has magnitude > UINT32_MAX,
    // even with the maximum cancellation from all lower trits.
    wire address_bad=|(sum_p[63:21]|sum_n[63:21]) || cout_p || cout_n ||
                     address_value<0 || address_value>34'sd4294967295;
    wire [31:0] jump_target=ex_jalr?{address_value[31:1],1'b0}:ex_pc+ex_imm;
    logic [3:0] ex_fault;
    always_comb begin
        ex_fault=0;
        if(ex_halt) ex_fault=4'd1; // explicit EBREAK termination
        else if(ex_illegal) ex_fault=4'd2;
        else if((ex_use1 && |(a_p&a_n)) || (ex_use2 && |(b_p&b_n))) ex_fault=4'd3;
        else if((ex_load || ex_store || ex_jalr) && address_bad) ex_fault=4'd4;
        else if((ex_load || ex_store) && address_value[1:0]!=0) ex_fault=4'd5;
        else if((ex_jump || (ex_branch && branch_condition)) && jump_target[1:0]!=0) ex_fault=4'd6;
        else if(!ex_dot && !ex_neg && !ex_branch && !ex_jump && (cout_p || cout_n)) ex_fault=4'd7;
    end
    wire redirect=ex_valid && !memory_wait && !fault_pending && ex_fault==0 &&
                  (ex_jump || (ex_branch && branch_condition));
    wire ex_failing=ex_valid && !memory_wait && ex_fault!=0;
    wire [127:0] link_rails=encode32(ex_pc+32'd4,1'b0);
    wire [63:0] result_p=ex_dot?dot_p:ex_neg?a_n:ex_jump?link_rails[127:64]:sum_p;
    wire [63:0] result_n=ex_dot?dot_n:ex_neg?a_p:ex_jump?link_rails[63:0]:sum_n;
    assign imem_addr=pc_reg;
    assign imem_req=rst_n && !trap && !fault_pending && !memory_wait && !load_hazard && !redirect && !ex_failing;
    assign dmem_addr=mem_addr;
    assign dmem_wdata_p=mem_sp;assign dmem_wdata_n=mem_sn;
    assign dmem_req=rst_n && mem_valid && mem_fault==0 && (mem_load||mem_store) && !trap;
    assign dmem_we=dmem_req && mem_store;
    assign trace_valid=wb_valid && wb_fault==0 && !trap;
    assign trace_trap=wb_valid && wb_fault!=0 && !trap;
    assign trace_wen=trace_valid && wb_write && wb_rd!=0;
    assign trace_pc=wb_pc;assign trace_insn=wb_inst;assign trace_rd=wb_rd;
    assign trace_p=wb_p;assign trace_n=wb_n;
    wire [6:0] flips;
    xbt_popcount64 flip_counter((wb_p^prev_destination_p)|(wb_n^prev_destination_n),flips);
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            pc_reg<=0;id_valid<=0;ex_valid<=0;mem_valid<=0;wb_valid<=0;fault_pending<=0;
            trap<=0;trap_cause<=0;cycle_count<=0;instret_count<=0;tritflip_count<=0;
            id_pc<=0;id_inst<=0;ex_pc<=0;ex_inst<=0;mem_pc<=0;mem_inst<=0;wb_pc<=0;wb_inst<=0;
            ex_rs1<=0;ex_rs2<=0;ex_rd<=0;mem_rd<=0;wb_rd<=0;
            ex_p1<=0;ex_n1<=0;ex_p2<=0;ex_n2<=0;mem_p<=0;mem_n<=0;mem_sp<=0;mem_sn<=0;wb_p<=0;wb_n<=0;
            ex_imm<=0;mem_addr<=0;ex_funct3<=0;ex_write<=0;ex_load<=0;ex_store<=0;
            ex_branch<=0;ex_jump<=0;ex_jalr<=0;ex_immop<=0;ex_dot<=0;ex_sub<=0;ex_neg<=0;
            ex_use1<=0;ex_use2<=0;ex_illegal<=0;ex_halt<=0;mem_write<=0;mem_load<=0;mem_store<=0;
            wb_write<=0;mem_fault<=0;wb_fault<=0;
        end else if(!trap) begin
            cycle_count<=cycle_count+1;
            if(trace_valid) instret_count<=instret_count+1;
            if(trace_wen) tritflip_count<=tritflip_count+{57'd0,flips};
            if(trace_trap) begin trap<=1;trap_cause<=wb_fault;end
            // WB drains once even while a memory request stalls all earlier stages.
            wb_valid<=mem_valid && !memory_wait;
            if(!memory_wait) begin
                wb_pc<=mem_pc;wb_inst<=mem_inst;wb_rd<=mem_rd;wb_write<=mem_write;wb_fault<=mem_fault;
                wb_p<=mem_load?dmem_rdata_p:mem_p;wb_n<=mem_load?dmem_rdata_n:mem_n;
                mem_valid<=ex_valid && !fault_pending;
                mem_pc<=ex_pc;mem_inst<=ex_inst;mem_rd<=ex_rd;mem_fault<=ex_fault;
                mem_p<=result_p;mem_n<=result_n;mem_sp<=b_p;mem_sn<=b_n;
                mem_addr<=address_value[31:0];mem_write<=ex_write;mem_load<=ex_load;mem_store<=ex_store;
                if(ex_failing) fault_pending<=1;
                ex_valid<=id_valid && !load_hazard && !redirect && !fault_pending && !ex_failing;
                ex_pc<=id_pc;ex_inst<=id_inst;ex_rs1<=id_rs1;ex_rs2<=id_rs2;ex_rd<=id_rd;
                ex_p1<=id_p1;ex_n1<=id_n1;ex_p2<=id_p2;ex_n2<=id_n2;ex_imm<=id_imm;ex_funct3<=funct3;
                ex_write<=id_write;ex_load<=id_load;ex_store<=id_store;ex_branch<=id_branch;
                ex_jump<=id_jump;ex_jalr<=id_jalr;ex_immop<=id_immop;ex_dot<=id_dot;ex_sub<=id_sub;ex_neg<=id_neg;
                ex_use1<=id_use1;ex_use2<=id_use2;ex_illegal<=id_illegal;ex_halt<=id_halt;
                if(redirect) begin pc_reg<=jump_target;id_valid<=0;end
                else if(ex_failing || fault_pending) id_valid<=0;
                else if(!load_hazard) begin
                    id_valid<=imem_req && fetch_ready;
                    if(imem_req && fetch_ready) begin id_pc<=pc_reg;id_inst<=imem_rdata;pc_reg<=pc_reg+4;end
                end
            end else begin
                // A stalled EX operand must retain a value forwarded by the retiring WB.
                ex_p1<=a_p;ex_n1<=a_n;ex_p2<=b_p;ex_n2<=b_n;
            end
        end
    end
endmodule
`default_nettype wire
