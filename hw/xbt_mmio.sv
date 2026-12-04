`default_nettype none
// Single-client, one-outstanding-command MMIO shell. All arithmetic outputs
// are retained until explicit acknowledgement; configuration is snapshotted.
module xbt_mmio (
    input wire clk,rst_n,req,write,input wire [7:0] addr,input wire [31:0] wdata,
    output wire ready,output reg error,output reg [31:0] rdata
);
    reg [31:0] config_words[0:14];
    reg [14:0] command;
    reg [31:0] tag,result_tag;
    reg busy,done;
    reg [1:0] result_status;
    reg [63:0] accepted,completed;
    reg [63:0] ap,an,bp,bn,rp,rn,scalar;
    reg [11:0] imm;
    reg [2:0] f3;reg [6:0] f7;
    reg bad_inputs;
    wire [63:0] result_p,result_n,aux_p,aux_n;
    wire signed [63:0] result_scalar;
    wire valid;
    wire operation_valid=valid && (f3==6 || f7==0) && (f3!=7 || !imm[11]);
    reg [319:0] held_result;
    reg [31:0] active_tag;
    integer i;
    wire [7:0] config_offset=addr-8'h20;
    wire reset_command=req && ready && write && addr==8'h10 && wdata==4;
    assign ready=rst_n;
    riscv_xbt_alu #(.USE_BRENT_KUNG(1)) alu(7'h0b,f3,f7,ap,an,bp,bn,rp,rn,scalar,imm,
                                          result_p,result_n,aux_p,aux_n,result_scalar,valid);
    always @* begin
        rdata=0;error=0;
        if(addr[1:0]!=0) error=1;
        else if(write) begin
            case(addr)
                8'h08:error=|(wdata & 32'hffff80f8);
                8'h0c:error=0;
                8'h10:error= !((wdata==1 && !busy && !done) || (wdata==2 && !busy) || wdata==4);
                default:begin
                    if(addr<8'h20 || addr>8'h58) error=1;
                    else if(addr==8'h58 && |wdata[31:12]) error=1;
                end
            endcase
        end else begin
            case(addr)
                8'h00:rdata=32'h58420101; // XBT, operation/ABI revision 1
                8'h04:rdata={28'd0,result_status,done,busy};
                8'h08:rdata={17'd0,command};
                8'h0c:rdata=tag;
                8'h88:rdata=result_tag;
                8'h90:rdata=accepted[31:0];8'h94:rdata=accepted[63:32];
                8'h98:rdata=completed[31:0];8'h9c:rdata=completed[63:32];
                default:begin
                    if(addr>=8'h20 && addr<=8'h58) rdata=config_words[config_offset[5:2]];
                    else if(addr>=8'h60 && addr<=8'h84) rdata=held_result[((addr-8'h60)>>2)*32+:32];
                    else error=1;
                end
            endcase
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            busy<=0;done<=0;result_status<=0;command<=0;tag<=0;result_tag<=0;active_tag<=0;
            accepted<=0;completed<=0;held_result<=0;
            ap<=0;an<=0;bp<=0;bn<=0;rp<=0;rn<=0;scalar<=0;imm<=0;f3<=0;f7<=0;bad_inputs<=0;
            for(i=0;i<15;i=i+1) config_words[i]<=0;
        end else if(reset_command) begin
            busy<=0;done<=0;result_status<=0;held_result<=0;accepted<=0;completed<=0;
            command<=0;tag<=0;result_tag<=0;active_tag<=0;
            ap<=0;an<=0;bp<=0;bn<=0;rp<=0;rn<=0;scalar<=0;imm<=0;f3<=0;f7<=0;bad_inputs<=0;
            for(i=0;i<15;i=i+1) config_words[i]<=0;
        end else begin
            if(busy) begin
                busy<=0;done<=1;completed<=completed+1'b1;result_tag<=active_tag;
                result_status<=bad_inputs?2'd1:!operation_valid?2'd2:2'd0;
                held_result<=(bad_inputs || !operation_valid)?320'd0:{result_scalar,aux_n,aux_p,result_n,result_p};
            end
            if(req && ready && write && !error) begin
                case(addr)
                    8'h08:command<=wdata[14:0];
                    8'h0c:tag<=wdata;
                    8'h10:begin
                        if(wdata==2) begin done<=0;result_status<=0;end
                        else if(wdata==1) begin
                            busy<=1;accepted<=accepted+1'b1;active_tag<=tag;
                            f3<=command[2:0];f7<=command[14:8];
                            ap<={config_words[1],config_words[0]};an<={config_words[3],config_words[2]};
                            bp<={config_words[5],config_words[4]};bn<={config_words[7],config_words[6]};
                            rp<={config_words[9],config_words[8]};rn<={config_words[11],config_words[10]};
                            scalar<={config_words[13],config_words[12]};imm<=config_words[14][11:0];
                            bad_inputs<= |((config_words[0]&config_words[2])|(config_words[1]&config_words[3])|
                                (config_words[4]&config_words[6])|(config_words[5]&config_words[7])|
                                (config_words[8]&config_words[10])|(config_words[9]&config_words[11])) ||
                                (command[2:0]==3 && config_words[12][7:0]>=243) ||
                                (command[2:0]==7 && config_words[14][7:0]>=243);
                        end
                    end
                    default:config_words[config_offset[5:2]]<=wdata;
                endcase
            end
        end
    end
endmodule
`default_nettype wire
