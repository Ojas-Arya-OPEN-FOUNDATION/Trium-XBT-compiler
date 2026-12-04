`default_nettype none
// Autonomous 16 x 768 projection self-test and repeated checksummed telemetry.
// uart_rx is reserved; this image does not implement a host command receiver.
module fpga_arty_a7_top #(parameter CLOCK_HZ=100000000, BAUD=115200)(
    input wire clk_100m,btn_rst_n,uart_rx,output wire uart_tx,output wire [3:0] led
);
    (* ASYNC_REG="TRUE" *) reg rst_meta,rst_n;
    always @(posedge clk_100m or negedge btn_rst_n)
        if(!btn_rst_n) begin rst_meta<=0;rst_n<=0;end
        else begin rst_meta<=1;rst_n<=rst_meta;end
    reg [25:0] heartbeat;
    reg [2:0] state;
    reg [15:0] row,block,checked_rows;
    reg passed,finished;
    reg [63:0] saved_cycles,saved_dots;
    wire load_ready,busy,done,error,out_valid;
    wire [15:0] out_row;
    wire signed [63:0] out_sum;
    wire [63:0] cycles,dots;
    wire [103:0] packed_weight=row[0] ? 104'b0 : {13{8'd242}};
    xbt_projection_engine #(.MAX_ROWS(16),.MAX_BLOCKS(12)) engine(
        .clk(clk_100m),.rst_n(rst_n),.load_valid(state<2),.load_ready(load_ready),
        .load_weight(state==1),.load_row(row),.load_block(block),.load_packed(packed_weight),
        .load_p(64'hffffffffffffffff),.load_n(64'b0),.start(state==2),
        .rows(16'd16),.blocks(16'd12),.tail_trits(7'd64),.busy(busy),.done(done),.error(error),
        .out_valid(out_valid),.out_ready(1'b1),.out_row(out_row),.out_sum(out_sum),
        .cycles(cycles),.accepted_dots(dots));
    always @(posedge clk_100m or negedge rst_n) begin
        if(!rst_n) begin
            heartbeat<=0;state<=0;row<=0;block<=0;checked_rows<=0;
            passed<=1;finished<=0;saved_cycles<=0;saved_dots<=0;
        end else begin
            heartbeat<=heartbeat+1'b1;
            if(state<2 && load_ready) begin
                if(block==11) begin
                    block<=0;
                    if(state==0) state<=1;
                    else if(row==15) begin row<=0;state<=2;end
                    else row<=row+1'b1;
                end else block<=block+1'b1;
            end
            if(state==2) state<=3;
            if(out_valid) begin
                checked_rows<=checked_rows+1'b1;
                if(out_row!=checked_rows || out_sum!=(out_row[0] ? -64'sd768 : 64'sd768)) passed<=0;
            end
            if(done && state==3) begin
                state<=4;finished<=1;saved_cycles<=cycles;saved_dots<=dots;
                if(error || checked_rows!=16 || dots!=192) passed<=0;
            end
        end
    end
    reg [255:0] packet;
    reg [7:0] checksum;
    integer j;
    always @* begin
        packet=0;packet[31:0]=32'h32544258;packet[39:32]=1;
        packet[47:40]={7'b0,passed};packet[63:48]=16;packet[79:64]=768;
        packet[159:96]=saved_cycles;packet[223:160]=saved_dots;packet[239:224]=checked_rows;
        checksum=0;
        for(j=0;j<31;j=j+1) checksum=checksum ^ packet[j*8+:8];
        packet[255:248]=checksum;
    end
    reg [4:0] byte_index;
    wire tx_ready;
    xbt_uart_tx #(.CLOCK_HZ(CLOCK_HZ),.BAUD(BAUD)) transmitter(
        .clk(clk_100m),.rst_n(rst_n),.valid(finished),.ready(tx_ready),
        .data(packet[byte_index*8+:8]),.tx(uart_tx));
    always @(posedge clk_100m or negedge rst_n)
        if(!rst_n) byte_index<=0;
        else if(finished && tx_ready) byte_index<=byte_index+1'b1;
    assign led={finished,finished && passed,busy,heartbeat[25]};
endmodule
`default_nettype wire
