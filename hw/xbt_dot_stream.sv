`default_nettype none
// Two arithmetic stages with independent elastic registers. Latency is two
// accepting clock edges; initiation interval is one when the sink is ready.
module xbt_dot_stream #(parameter TAG_WIDTH=8)(
    input wire clk,rst_n,
    input wire in_valid,output wire in_ready,
    input wire [63:0] a_p,a_n,b_p,b_n,
    input wire [TAG_WIDTH-1:0] in_tag,
    output wire out_valid,input wire out_ready,
    output wire signed [7:0] out_dot,
    output wire [TAG_WIDTH-1:0] out_tag
);
    wire [63:0] pp=(a_p&b_p)|(a_n&b_n),nn=(a_p&b_n)|(a_n&b_p);
    wire [6:0] cp0,cp1,cn0,cn1;
    xbt_popcount64 p0({32'd0,pp[31:0]},cp0);
    xbt_popcount64 p1({32'd0,pp[63:32]},cp1);
    xbt_popcount64 n0({32'd0,nn[31:0]},cn0);
    xbt_popcount64 n1({32'd0,nn[63:32]},cn1);
    reg s_valid,r_valid;
    reg [5:0] sp0,sp1,sn0,sn1;
    reg [TAG_WIDTH-1:0] s_tag,r_tag;
    reg signed [7:0] r_dot;
    wire [6:0] positive_total={1'b0,sp0}+{1'b0,sp1};
    wire [6:0] negative_total={1'b0,sn0}+{1'b0,sn1};
    wire r_ready=!r_valid || out_ready;
    assign in_ready=rst_n && (!s_valid || r_ready);
    assign out_valid=rst_n && r_valid;
    assign out_dot=r_dot;assign out_tag=r_tag;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            s_valid<=0;r_valid<=0;sp0<=0;sp1<=0;sn0<=0;sn1<=0;s_tag<=0;r_tag<=0;r_dot<=0;
        end else begin
            if(r_ready) begin
                r_valid<=s_valid;
                if(s_valid) begin
                    r_dot <= $signed({1'b0,positive_total})-$signed({1'b0,negative_total});
                    r_tag<=s_tag;
                end
            end
            if(in_ready) begin
                s_valid<=in_valid;
                if(in_valid) begin
                    sp0<=cp0[5:0];sp1<=cp1[5:0];sn0<=cn0[5:0];sn1<=cn1[5:0];s_tag<=in_tag;
                end
            end
        end
    end
endmodule
`default_nettype wire
