"""Interface tests: inspect serial pins and external ready/valid transactions."""
from .rtl_tests import COMMON


def fpga_tb():
    return COMMON+'''
wire tx;wire [3:0] led;
fpga_arty_a7_top #(.CLOCK_HZ(800),.BAUD(100)) dut(clk,rst_n,1'b1,tx,led);
reg [7:0] packet[0:31];reg [7:0] check_byte;integer i,j,round;
task receive_byte(output reg [7:0] value);
begin
  @(negedge tx);repeat(4) @(posedge clk);
  if(tx!==0)$fatal(1,"start bit");
  for(j=0;j<8;j=j+1) begin repeat(8) @(posedge clk);value[j]=tx;end
  repeat(8) @(posedge clk);if(tx!==1)$fatal(1,"stop bit");
end endtask
initial begin
  repeat(3) @(negedge clk);rst_n=1;
  for(round=0;round<2;round=round+1) begin
    for(i=0;i<32;i=i+1)receive_byte(packet[i]);
    if({packet[3],packet[2],packet[1],packet[0]}!==32'h32544258)$fatal(1,"magic");
    if(packet[4]!=1 || packet[5]!=1 || packet[6]!=16 || packet[7]!=0 ||
       packet[8]!=0 || packet[9]!=3 || packet[28]!=16 || packet[29]!=0)$fatal(1,"workload");
    if({packet[27],packet[26],packet[25],packet[24],packet[23],packet[22],packet[21],packet[20]}!==64'd192)$fatal(1,"dot count");
    if({packet[19],packet[18],packet[17],packet[16],packet[15],packet[14],packet[13],packet[12]}==0)$fatal(1,"cycle count");
    check_byte=0;for(i=0;i<32;i=i+1)check_byte=check_byte^packet[i];
    if(check_byte!==0 || led[3:2]!==2'b11)$fatal(1,"checksum or LEDs");
  end
  $display("TRACK2_PASS fpga serial packets=2 rows=16 K=768 dots=192");$finish;
end
endmodule
'''


def rocc_tb(transport=False):
    source=COMMON+'''
reg valid=0,ready=0,xd=1;wire cmd_ready,resp_valid,busy,irq;
reg [6:0] op=7'h0b,f7=0;reg [2:0] f3=3;
reg [4:0] rd=1,rs1=0,rs2=0;reg [63:0] scalar=242;
wire [4:0] resp_rd;wire [63:0] data;
riscv_xbt_rocc_adapter dut(.clk(clk),.rst_n(rst_n),.rocc_cmd_valid(valid),.rocc_cmd_ready(cmd_ready),
.rocc_cmd_inst_opcode(op),.rocc_cmd_inst_rd(rd),.rocc_cmd_inst_rs1(rs1),.rocc_cmd_inst_rs2(rs2),
.rocc_cmd_inst_funct3(f3),.rocc_cmd_inst_funct7(f7),.rocc_cmd_inst_xd(xd),
.rocc_cmd_inst_xs1(1'b1),.rocc_cmd_inst_xs2(1'b1),.rocc_cmd_rs1_data(scalar),.rocc_cmd_rs2_data(64'b0),
.rocc_resp_valid(resp_valid),.rocc_resp_ready(ready),.rocc_resp_rd(resp_rd),.rocc_resp_data(data),
.rocc_busy(busy),.rocc_interrupt(irq));
task send;begin
  @(negedge clk);valid=1;while(!cmd_ready)@(negedge clk);
  @(negedge clk);valid=0;
end endtask
task drain(input [4:0] expected_rd,input [63:0] expected_data);begin
  repeat(5)begin
    if(!resp_valid || data!==expected_data || resp_rd!==expected_rd || cmd_ready)$fatal(1,"unstable response");
    @(negedge clk);
  end
  ready=1;@(negedge clk);ready=0;
  if(resp_valid)$fatal(1,"duplicate response");
end endtask
initial begin
  repeat(3)@(negedge clk);rst_n=1;
  send();scalar=0;rd=7;drain(1,31);
  // Five +1 lanes dotted with themselves, then again after scalar writeback.
  f3=2;rs1=1;rs2=1;rd=1;send();rd=9;drain(1,5);
  rd=2;send();drain(2,5);
  // Reject multi-output operation without mutating its destination.
  f3=0;rd=1;send();drain(1,0);if(!irq)$fatal(1,"missing unsupported interrupt");
  f3=2;rd=3;send();drain(3,5);
  // Reset must cancel a stalled response and clear error state.
  send();rst_n=0;@(negedge clk);rst_n=1;@(negedge clk);
  if(resp_valid || irq || busy)$fatal(1,"reset failed");
  $display("TRACK2_PASS rocc stalls scalar_writeback rejection reset");$finish;
end
endmodule
'''
    if transport:
        source=source.replace('riscv_xbt_rocc_adapter dut','riscv_xbt_rocc_adapter #(.ROCC_TRANSPORT(1)) dut')
        source=source.replace('.rocc_cmd_inst_funct3(f3),.rocc_cmd_inst_funct7(f7)', ".rocc_cmd_inst_funct3(3'd7),.rocc_cmd_inst_funct7(7'd0)")
        source=source.replace('.rocc_cmd_rs2_data(64\'b0)',".rocc_cmd_rs2_data({54'b0,f7,f3})")
    return source
