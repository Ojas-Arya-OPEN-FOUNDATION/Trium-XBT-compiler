"""Generate deterministic testbenches with independent expected values."""
import random
from .cpu_reference import rails,execute,addi,arithmetic,load,store,branch,jal,LIMIT

COMMON='''`timescale 1ns/1ps
module tb;
reg clk=0; always #5 clk=~clk;
reg rst_n=0;
initial begin #200000; $fatal(1,"watchdog expired"); end
'''


def cpu_programs():
    words=[addi(1,0,2),addi(2,0,-2),addi(3,0,2047),addi(4,0,-2048),
           arithmetic(5,1,2),arithmetic(6,3,4,True),store(1,0,12),load(7,0,12),arithmetic(8,7,1),
           branch(8,8,8,0),addi(9,0,-99),addi(9,0,1),branch(1,2,8,5),addi(9,0,-99),
           addi(10,0,0),addi(11,0,7),addi(10,10,1),branch(10,11,-4,4),
           addi(12,0,13),addi(13,0,-13),(13<<20)|(12<<15)|(2<<12)|(14<<7)|0x0b,
           (12<<15)|(4<<12)|(15<<7)|0x0b,jal(16,8),addi(9,0,-99)]
    # JALR skips one instruction; link is checked by the trace oracle.
    target=(len(words)+3)*4
    words += [addi(17,0,target),(17<<15)|(18<<7)|0x67,addi(9,0,-99)]
    rng=random.Random(20261203)
    for _ in range(160):
        rd=rng.randrange(1,25);a=rng.randrange(25);b=rng.randrange(25)
        choice=rng.randrange(5)
        if choice==0:words.append(addi(rd,a,rng.randrange(-99,100)))
        elif choice in (1,2):words.append(arithmetic(rd,a,b,choice==2))
        elif choice==3:words.append(store(a,0,4*rng.randrange(32)))
        else:words.append(load(rd,0,4*rng.randrange(32)))
    words += [0x00100073]
    return {"cpu_trace":(words,{}),
            "cpu_illegal_mul":([addi(1,0,2),0x02108133,store(1,0,0)],{}),
            "cpu_alignment":([addi(1,0,6),load(2,1,0),store(1,0,0)],{}),
            "cpu_negative_address":([addi(1,0,-4),load(2,1,0)],{}),
            "cpu_high_address":([load(2,1,0)],{1:3**22}),
            "cpu_jump_alignment":([jal(1,2),store(1,0,0)],{}),
            "cpu_zero_register":([addi(0,0,17),store(0,0,0),0x00100073],{}),
            "cpu_high_compare":([branch(1,2,8,4),addi(3,0,99),0x00100073],{1:-(3**63),2:3**63}),
            "cpu_overflow":([addi(2,1,1),store(2,0,0)],{1:LIMIT})}


def cpu_tb(words,initial,wait_states):
    trace,fault,memory=execute(words,initial)
    init='\n'.join(f"rom[{i}]=32'h{v:08x};" for i,v in enumerate(words))
    preload='\n'.join(f"dut.rf_inst.rf_p[{r}]=64'h{rails(v)[0]:016x};dut.rf_inst.rf_n[{r}]=64'h{rails(v)[1]:016x};" for r,v in initial.items())
    cases=[]
    for i,(pc,ins,rd,value,wen) in enumerate(trace):
        p,n=rails(value)
        check=f"if(tp!==32'd{pc} || ti!==32'h{ins:08x} || tw!==1'b{int(wen)}) $fatal(1,\"trace {i} pc=%h ins=%h wen=%b\",tp,ti,tw);"
        if wen:check+=f"if(tr!==5'd{rd} || rp!==64'h{p:016x} || rn!==64'h{n:016x}) $fatal(1,\"value {i} rd=%d p=%h n=%h\",tr,rp,rn);"
        cases.append(f"{i}:begin {check} end")
    memory_checks=[]
    for addr in range(0,128,4):
        p,n=rails(memory.get(addr,0))
        memory_checks.append(f"if(mp[{addr//4}]!==64'h{p:016x} || mn[{addr//4}]!==64'h{n:016x}) $fatal(1,\"memory {addr}\");")
    return COMMON+f'''
reg [31:0] rom[0:511];reg [63:0] mp[0:63],mn[0:63];
wire [31:0] ia,da;wire ir,dr,dw;wire [63:0] dp,dn;
wire trap,tv,tt,tw;wire [3:0] cause;wire [31:0] tp,ti;wire [4:0] tr;wire [63:0] rp,rn,cycles,retired,flips;
integer ticks=0,seen=0,i,stores=0;
wire iready=(ticks%5!=1);wire dready=(ticks%7==0);
trium_cpu_core #(.WAIT_STATES({int(wait_states)})) dut(
.clk(clk),.rst_n(rst_n),.imem_addr(ia),.imem_rdata(rom[ia[10:2]]),.imem_req(ir),.imem_ready(iready),
.dmem_addr(da),.dmem_wdata_p(dp),.dmem_wdata_n(dn),.dmem_rdata_p(mp[da[7:2]]),.dmem_rdata_n(mn[da[7:2]]),
.dmem_we(dw),.dmem_req(dr),.dmem_ready(dready),.cycle_count(cycles),.instret_count(retired),.tritflip_count(flips),
.trap(trap),.trap_cause(cause),.trace_valid(tv),.trace_trap(tt),.trace_wen(tw),.trace_pc(tp),.trace_insn(ti),.trace_rd(tr),.trace_p(rp),.trace_n(rn));
initial begin
for(i=0;i<512;i=i+1)rom[i]=32'h00100073;
for(i=0;i<64;i=i+1)begin mp[i]=0;mn[i]=0;end
{init}
repeat(3)@(negedge clk);rst_n=1;
{preload}
end
always @(negedge clk) ticks=ticks+1;
always @(posedge clk) if(rst_n) begin
if(dr && dw && ({int(not wait_states)} || dready))begin mp[da[7:2]]<=dp;mn[da[7:2]]<=dn;stores=stores+1;end
if(tv)begin
case(seen)
{chr(10).join(cases)}
default:$fatal(1,"unexpected retirement");endcase
seen=seen+1;end
if(tt) begin
if(tp!==32'd{fault[0]} || ti!==32'h{fault[1]:08x})$fatal(1,"wrong trap PC/insn");
end
#1;
if(trap)begin
if(cause!==4'd{fault[2]} || seen!={len(trace)} || retired!={len(trace)})$fatal(1,"retirement/trap count seen=%d retired=%d cause=%d",seen,retired,cause);
{chr(10).join(memory_checks)}
$display("TRACK2_PASS cpu trace=%0d cycles=%0d",seen,cycles);$finish;end
end
endmodule
'''


def primitive_tb():
    rng=random.Random(6112);lines=[]
    for b in range(256):
        v=b-121 if b<243 else 0;p,n=rails(v)
        lines.append(f"byte_in=8'd{b};#1;if(lp!==64'h{p:x} || ln!==64'h{n:x} || lp!==ap || ln!==an)$fatal(1,\"decoder {b}\");")
    for i in range(400):
        a=[rng.randrange(-1,2) for _ in range(64)];b=[rng.randrange(-1,2) for _ in range(64)]
        pa=sum((x==1)<<k for k,x in enumerate(a));na=sum((x==-1)<<k for k,x in enumerate(a))
        pb=sum((x==1)<<k for k,x in enumerate(b));nb=sum((x==-1)<<k for k,x in enumerate(b))
        dot=sum(x*y for x,y in zip(a,b))
        lines.append(f"a_p=64'h{pa:x};a_n=64'h{na:x};b_p=64'h{pb:x};b_n=64'h{nb:x};#1;if(dot!={dot} || bp!==kp || bn!==kn || bc!==kc)$fatal(1,\"primitive {i}\");")
    return COMMON+'''reg [7:0] byte_in;wire [63:0] lp,ln,ap,an;
reg [63:0] a_p,a_n,b_p,b_n;wire signed [63:0] dot;
wire [63:0] bp,bn,kp,kn;wire [1:0] bc,kc;
xbt_base243_decoder lut(byte_in,lp,ln);
xbt_base243_decoder_arithmetic arithmetic(byte_in,ap,an);
xbt_planar_dot64 d(a_p,a_n,b_p,b_n,dot);
xbt_brent_kung_adder64 bk(a_p,a_n,b_p,b_n,1'b0,1'b0,bp,bn,bc[1],bc[0]);
xbt_kogge_stone_adder64_v2 ks(a_p,a_n,b_p,b_n,1'b0,1'b0,kp,kn,kc[1],kc[0]);
initial begin
'''+ '\n'.join(lines)+'''\n$display("TRACK2_PASS primitives checks=656");$finish;end
endmodule
'''


def stream_tb(stalls=True):
    source=COMMON+'''
reg iv=0,oready=0;wire ready,ov;reg [63:0] ap=0,an=0,bp=0,bn=0;
reg [7:0] tag=0;wire [7:0] otag;wire signed [7:0] dot;
integer sent=0,seen=0,cycle=0,k,expectation[0:255];reg stalled=0,accepted=0;reg [15:0] held;
xbt_dot_stream d(clk,rst_n,iv,ready,ap,an,bp,bn,tag,ov,oready,dot,otag);
initial begin
repeat(3)@(negedge clk);rst_n=1;
// Queue work and reset it before it can be delivered.
iv=1;ap=1;bp=1;@(negedge clk);rst_n=0;iv=0;
repeat(2)@(negedge clk);rst_n=1;
while(seen<200)begin
@(negedge clk);cycle=cycle+1;oready=(cycle%7>2);
if(!iv || accepted) begin
iv=(sent<200 && cycle%3!=0);tag=sent[7:0];
ap=64'hd52a7319a52b11ff ^ (64'h12345678*sent);an=~ap;
bp=64'h76543210abcdef55 ^ (64'hfedcba98*sent);bn=~bp;
end
@(posedge clk);
accepted=iv && ready;
if(iv && ready)begin
expectation[sent]=0;
for(k=0;k<64;k=k+1)expectation[sent]=expectation[sent]+((ap[k]==bp[k])?1:-1);
sent=sent+1;end
if(stalled && (!ov || {otag,dot}!==held))$fatal(1,"unstable stalled response");
stalled=ov && !oready;held={otag,dot};
if(ov && oready)begin
if(otag!==seen[7:0] || $signed(dot)!=expectation[seen])$fatal(1,"stream mismatch %d",seen);
seen=seen+1;end
end
$display("TRACK2_PASS stream responses=%0d cycles=%0d",seen,cycle);$finish;
end
endmodule
'''
    if not stalls:
        source=source.replace('oready=(cycle%7>2)','oready=1').replace('sent<200 && cycle%3!=0','sent<200')
        source=source.replace('$display("TRACK2_PASS stream', 'if(cycle!=202)$fatal(1,"initiation interval or latency");\n$display("TRACK2_PASS stream')
    return source


def projection_tb(rows=5,blocks=3,tail=7,pattern=None,stalls=True,reset_during=False):
    rng=random.Random(8801);k=(blocks-1)*64+tail
    a=[rng.randrange(-1,2) if pattern is None else 1 for _ in range(blocks*64)]
    w=[[rng.randrange(-1,2) if pattern is None else pattern for _ in range(blocks*64)] for _ in range(rows)]
    lines=[]
    for b in range(blocks):
        av=a[b*64:b*64+64];p=sum((x==1)<<j for j,x in enumerate(av));n=sum((x==-1)<<j for j,x in enumerate(av))
        lines.append(f"load(0,0,{b},104'd0,64'h{p:x},64'h{n:x});")
    for r in range(rows):
        for b in range(blocks):
            digits=w[r][b*64:b*64+64]+[0]
            packed=sum(sum((digits[g*5+j]+1)*3**j for j in range(5))<<(8*g) for g in range(13))
            lines.append(f"load(1,{r},{b},104'h{packed:026x},0,0);")
    checks='\n'.join(f"{r}:if(os!==64'sd{v})$fatal(1,\"projection row {r}\");" if v>=0 else f"{r}:if(os!==-64'sd{-v})$fatal(1,\"projection row {r}\");" for r,v in enumerate(sum(x*y for x,y in zip(a[:k],row[:k])) for row in w))
    source=COMMON+'''
reg lv=0,lw=0,start=0,oready=0;wire lr,busy,done,error,ov;reg [15:0] row=0,block=0;
reg [103:0] packed_data=0;reg [63:0] p=0,n=0;wire [15:0] orow;wire signed [63:0] os;
wire [63:0] cycles,dots;integer seen=0,ticks=0;reg held=0;reg [79:0] previous;
xbt_projection_engine #(.MAX_ROWS(5),.MAX_BLOCKS(3)) dut(clk,rst_n,lv,lr,lw,row,block,packed_data,p,n,
start,16'd5,16'd3,7'd7,busy,done,error,ov,oready,orow,os,cycles,dots);
task load(input weight,input [15:0] r,b,input [103:0] data,input [63:0] ap,an);
begin @(negedge clk);lv=1;lw=weight;row=r;block=b;packed_data=data;p=ap;n=an;
@(negedge clk);lv=0;end endtask
initial begin
repeat(3)@(negedge clk);rst_n=1;
// Missing configuration must fail rather than read uninitialized memory.
start=1;@(negedge clk);start=0;if(!error || !done || busy)$fatal(1,"missing data accepted");
load(1,0,0,{13{8'd255}},0,0);if(!error)$fatal(1,"invalid packed bytes accepted");
load(0,0,0,0,1,1);if(!error)$fatal(1,"overlapping rails accepted");
'''+ '\n'.join(lines)+'''
@(negedge clk);start=1;@(negedge clk);start=0;
wait(done);#1;
if(error || seen!=5 || dots!=15)$fatal(1,"projection completion");
$display("TRACK2_PASS projection rows=%0d dots=%0d cycles=%0d",seen,dots,cycles);$finish;
end
always @(negedge clk)begin ticks=ticks+1;oready=(ticks%9>=5);end
always @(posedge clk)if(rst_n)begin
if(held && (!ov || {orow,os}!==previous))$fatal(1,"projection backpressure");
held=ov && !oready;previous={orow,os};
if(ov && oready)begin
if(orow!=seen)$fatal(1,"row order");case(seen)
'''+checks+'''
default:$fatal(1,"excess row");endcase seen=seen+1;end
end
endmodule
'''
    source=source.replace('.MAX_ROWS(5),.MAX_BLOCKS(3)',f'.MAX_ROWS({rows}),.MAX_BLOCKS({blocks})')
    source=source.replace("start,16'd5,16'd3,7'd7",f"start,16'd{rows},16'd{blocks},7'd{tail}")
    source=source.replace('seen!=5 || dots!=15',f'seen!={rows} || dots!={rows*blocks}')
    if not stalls:source=source.replace('oready=(ticks%9>=5)','oready=1')
    if reset_during:
        anchor='@(negedge clk);start=1;@(negedge clk);start=0;\nwait(done);#1;'
        restart='''@(negedge clk);start=1;@(negedge clk);start=0;
@(negedge clk);rst_n=0;repeat(2)@(negedge clk);rst_n=1;
if(busy || ov || dots!=0)$fatal(1,"reset did not cancel projection");
start=1;@(negedge clk);start=0;
if(!error || !done || busy)$fatal(1,"reset retained loaded flags");
'''+ '\n'.join(lines)+'\n'+anchor
        source=source.replace(anchor,restart)
    return source
