from .rtl_tests import COMMON


def mmio_tb():
    return COMMON+'''
reg req=0,write=0;reg [7:0] addr=0;reg [31:0] wdata=0;
wire ready,error;wire [31:0] rdata;
xbt_mmio dut(clk,rst_n,req,write,addr,wdata,ready,error,rdata);
task put(input [7:0] a,input [31:0] d,input bad);begin
@(negedge clk);req=1;write=1;addr=a;wdata=d;#1;
if(!ready || error!==bad)$fatal(1,"write error address=%h",a);
@(negedge clk);req=0;write=0;end endtask
task check(input [7:0] a,input [31:0] expected);begin
@(negedge clk);req=1;write=0;addr=a;#1;
if(!ready || error || rdata!==expected)$fatal(1,"read address=%h got=%h expected=%h",a,rdata,expected);
@(negedge clk);req=0;end endtask
initial begin
repeat(3)@(negedge clk);rst_n=1;
check(0,32'h58420101);put(8'h08,2,0);put(8'h0c,32'h12345678,0);
put(8'h20,31,0);put(8'h30,31,0);put(8'h10,1,0);
// Change shadow configuration while command owns its snapshot.
req=1;write=1;addr=8'h20;wdata=0;@(negedge clk);req=0;write=0;
check(4,2);check(8'h80,5);check(8'h88,32'h12345678);
put(8'h10,1,1);check(8'h80,5);check(8'h90,1);check(8'h98,1);
put(8'h60,0,1);put(8'h21,0,1);put(8'h08,8,1);
// BTHA exposes its auxiliary carry instead of silently dropping it.
put(8'h10,2,0);put(8'h08,0,0);put(8'h20,1,0);put(8'h30,1,0);
put(8'h10,1,0);check(4,2);check(8'h60,0);check(8'h68,1);check(8'h70,1);check(8'h78,0);
// Invalid dual rails complete with status 1 and deterministic zero result.
put(8'h10,2,0);put(8'h28,1,0);put(8'h10,1,0);check(4,6);check(8'h60,0);
// Unsupported GROUP2 selector completes with status 2.
put(8'h10,2,0);put(8'h28,0,0);put(8'h08,32'h7f06,0);put(8'h10,1,0);check(4,10);
put(8'h10,4,0);check(4,0);check(8'h90,0);check(8'h88,0);check(8'h20,0);
$display("TRACK2_PASS mmio snapshot ownership auxiliary invalid reset");$finish;
end
endmodule
'''


def wishbone_tb():
    return COMMON+'''
reg cyc=0,stb=0,we=0;reg [29:0] adr=0;reg [31:0] wd=0;reg [3:0] sel=15;reg [2:0] cti=0;
wire ack,err;wire [31:0] rd;
xbt_wishbone dut(clk,rst_n,cyc,stb,we,adr,wd,sel,cti,ack,err,rd);
task transfer(input writing,input [7:0] address,input [31:0] value,input bad);begin
@(negedge clk);cyc=1;stb=1;we=writing;adr={24'd0,address[7:2]};wd=value;
@(posedge clk);#1;if(ack!==!bad || err!==bad)$fatal(1,"wishbone response");
if(!writing && !bad && rd!==value)$fatal(1,"wishbone read");
@(negedge clk);cyc=0;stb=0;@(negedge clk);
end endtask
initial begin
repeat(3)@(negedge clk);rst_n=1;
transfer(0,0,32'h58420101,0);
transfer(1,8'h08,2,0);transfer(1,8'h20,1,0);transfer(1,8'h30,1,0);
transfer(1,8'h10,1,0);transfer(0,8'h80,1,0);transfer(0,8'h90,1,0);
sel=1;transfer(1,8'h10,4,1);sel=15;transfer(0,8'h90,1,0);
cti=2;transfer(0,0,0,1);cti=0;
transfer(1,8'h10,4,0);transfer(0,8'h90,0,0);
$display("TRACK2_PASS wishbone handshake byte_select burst_rejection");$finish;
end
endmodule
'''
