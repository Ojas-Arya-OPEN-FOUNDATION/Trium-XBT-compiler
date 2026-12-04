`default_nettype none
// Wishbone classic 32-bit word-addressed wrapper. One beat per ack/error.
module xbt_wishbone(
    input wire clk,rst_n,cyc,stb,we,input wire [29:0] adr,
    input wire [31:0] dat_w,input wire [3:0] sel,input wire [2:0] cti,
    output reg ack,err,output reg [31:0] dat_r
);
    wire request=cyc && stb && !ack && !err;
    wire malformed=(we && sel!=4'hf) || cti!=0;
    wire ready,error;wire [31:0] data;
    xbt_mmio mmio(clk,rst_n,request && !malformed,we,{adr[5:0],2'b00},dat_w,ready,error,data);
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin ack<=0;err<=0;dat_r<=0;end
        else begin
            ack<=0;err<=0;
            if(request && ready) begin
                err<=malformed || error;ack<=!(malformed || error);dat_r<=data;
            end
        end
    end
endmodule
`default_nettype wire
