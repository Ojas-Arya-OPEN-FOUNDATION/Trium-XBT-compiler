`default_nettype none
// Ready/valid 8N1 transmitter; CLOCK_HZ/BAUD must be at least two.
module xbt_uart_tx #(parameter CLOCK_HZ=100000000, BAUD=115200)(
    input wire clk,rst_n,valid,output wire ready,input wire [7:0] data,output wire tx
);
    localparam DIVISOR=CLOCK_HZ/BAUD;
    reg [31:0] timer;
    reg [3:0] remaining;
    reg [9:0] frame;
    assign ready=rst_n && remaining==0;
    assign tx=remaining==0 ? 1'b1 : frame[0];
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin timer<=0;remaining<=0;frame<=10'h3ff;end
        else if(remaining!=0) begin
            if(timer==0) begin
                frame<={1'b1,frame[9:1]};remaining<=remaining-1'b1;timer<=DIVISOR-1;
            end else timer<=timer-1'b1;
        end else if(valid) begin
            frame<={1'b1,data,1'b0};remaining<=10;timer<=DIVISOR-1;
        end
    end
endmodule
`default_nettype wire
