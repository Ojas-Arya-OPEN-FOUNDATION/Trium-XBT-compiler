`default_nettype none
// Packed-weight GEMV engine. Activations are reused across output rows.
// Configuration writes are accepted only while idle. Each weight word holds
// 13 Base-243 bytes (65 storage trits; the 65th is discarded). Last-word padding
// is masked on both operands. No vendor IP is needed for simulation/synthesis.
module xbt_projection_engine #(
    parameter MAX_ROWS=16, parameter MAX_BLOCKS=16
)(
    input wire clk,rst_n,
    input wire load_valid,output wire load_ready,input wire load_weight,
    input wire [15:0] load_row,load_block,
    input wire [103:0] load_packed,
    input wire [63:0] load_p,load_n,
    input wire start,input wire [15:0] rows,blocks,
    input wire [6:0] tail_trits,
    output reg busy,done,error,
    output reg out_valid,input wire out_ready,
    output reg [15:0] out_row,output reg signed [63:0] out_sum,
    output reg [63:0] cycles,accepted_dots
);
    (* ram_style="block" *) reg [103:0] weights[0:MAX_ROWS*MAX_BLOCKS-1];
    reg [63:0] acts_p[0:MAX_BLOCKS-1],acts_n[0:MAX_BLOCKS-1];
    localparam BLOCK_INDEX_WIDTH=(MAX_BLOCKS<2)?1:$clog2(MAX_BLOCKS);
    reg [MAX_ROWS*MAX_BLOCKS-1:0] weight_loaded;
    reg [MAX_BLOCKS-1:0] act_loaded;
    reg [15:0] active_rows,active_blocks,issue_row,issue_block;
    reg [6:0] active_tail;
    reg issuing,request_valid;
    reg [103:0] request_weight;
    reg [63:0] request_p,request_n,request_mask;
    reg [16:0] request_tag;
    wire dot_in_ready,dot_valid,dot_ready;
    wire signed [7:0] dot_value;
    wire [16:0] dot_tag;
    wire [63:0] weight_p,weight_n;
    wire [831:0] decoded_p,decoded_n;
    // Keep the memory output registers free of reset so FPGA tools can infer
    // synchronous block RAM. request_valid resets and protects unread data.
    wire read_enable=rst_n && issuing && (!request_valid || dot_in_ready);
    always @(posedge clk) if(read_enable) begin
        request_weight<=weights[issue_row*MAX_BLOCKS+issue_block];
        request_p<=acts_p[issue_block[BLOCK_INDEX_WIDTH-1:0]];
        request_n<=acts_n[issue_block[BLOCK_INDEX_WIDTH-1:0]];
    end
    genvar g;
    generate for(g=0;g<13;g=g+1) begin: decode_bytes
        xbt_base243_decoder dec(request_weight[g*8+:8],decoded_p[g*64+:64],decoded_n[g*64+:64]);
    end
    for(g=0;g<64;g=g+1) begin: gather
        assign weight_p[g]=decoded_p[(g/5)*64+(g%5)];
        assign weight_n[g]=decoded_n[(g/5)*64+(g%5)];
    end endgenerate
    xbt_dot_stream #(.TAG_WIDTH(17)) dot_unit(
        .clk(clk),.rst_n(rst_n),.in_valid(request_valid),.in_ready(dot_in_ready),
        .a_p(request_p & request_mask),.a_n(request_n & request_mask),
        .b_p(weight_p & request_mask),.b_n(weight_n & request_mask),.in_tag(request_tag),
        .out_valid(dot_valid),.out_ready(dot_ready),.out_dot(dot_value),.out_tag(dot_tag));
    localparam ACC_WIDTH=$clog2(MAX_BLOCKS*64+1)+1;
    reg signed [ACC_WIDTH-1:0] accumulator;
    wire signed [ACC_WIDTH-1:0] extended_dot={{(ACC_WIDTH-8){dot_value[7]}},dot_value};
    wire signed [ACC_WIDTH-1:0] next_sum=accumulator+extended_dot;
    assign dot_ready=!out_valid || out_ready;
    assign load_ready=rst_n && !busy && !out_valid && !start;
    integer r,b,j;
    reg loaded,packed_valid;
    wire valid_load=load_valid && load_ready && load_block<MAX_BLOCKS &&
        (load_weight ? (load_row<MAX_ROWS && packed_valid) : !(|(load_p&load_n)));
    // Array writes must also live in a clock-only process. An asynchronous
    // reset process can force the frontend to expand memories into registers.
    always @(posedge clk) if(valid_load) begin
        if(load_weight) weights[load_row*MAX_BLOCKS+load_block]<=load_packed;
        else begin
            acts_p[load_block[BLOCK_INDEX_WIDTH-1:0]]<=load_p;
            acts_n[load_block[BLOCK_INDEX_WIDTH-1:0]]<=load_n;
        end
    end
    always @* begin
        loaded=1;
        for(r=0;r<MAX_ROWS;r=r+1)
            for(b=0;b<MAX_BLOCKS;b=b+1)
                if(r<rows && b<blocks && !weight_loaded[r*MAX_BLOCKS+b]) loaded=0;
        for(b=0;b<MAX_BLOCKS;b=b+1) if(b<blocks && !act_loaded[b]) loaded=0;
        packed_valid=1;
        for(j=0;j<13;j=j+1) if(load_packed[j*8+:8]>=243) packed_valid=0;
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            busy<=0;done<=0;error<=0;out_valid<=0;out_row<=0;out_sum<=0;
            cycles<=0;accepted_dots<=0;weight_loaded<=0;act_loaded<=0;
            active_rows<=0;active_blocks<=0;active_tail<=0;issue_row<=0;issue_block<=0;
            issuing<=0;request_valid<=0;
            request_mask<=0;request_tag<=0;accumulator<=0;
        end else begin
            done<=0;
            if(busy) cycles<=cycles+1;
            if(load_valid && load_ready) begin
                if(load_block>=MAX_BLOCKS || (load_weight && (load_row>=MAX_ROWS || !packed_valid)) ||
                   (!load_weight && |(load_p&load_n))) error<=1;
                else if(load_weight) begin
                    weight_loaded[load_row*MAX_BLOCKS+load_block]<=1;
                end else begin
                    act_loaded[load_block[BLOCK_INDEX_WIDTH-1:0]]<=1;
                end
            end
            if(start && !busy && !out_valid) begin
                error<=0;
                if(rows==0 || rows>MAX_ROWS || blocks==0 || blocks>MAX_BLOCKS ||
                   tail_trits==0 || tail_trits>64 || !loaded) begin error<=1;done<=1;end
                else begin
                    active_rows<=rows;active_blocks<=blocks;active_tail<=tail_trits;
                    issue_row<=0;issue_block<=0;issuing<=1;busy<=1;cycles<=0;accepted_dots<=0;accumulator<=0;
                end
            end
            // One synchronous memory-read stage, elastic when the dot pipeline stalls.
            if(!request_valid || dot_in_ready) begin
                request_valid<=issuing;
                if(issuing) begin
                    request_mask<=issue_block==active_blocks-1 ? (64'hffffffffffffffff>>(64-active_tail)) : 64'hffffffffffffffff;
                    request_tag<={issue_row,issue_block==active_blocks-1};
                    if(issue_block==active_blocks-1) begin
                        issue_block<=0;
                        if(issue_row==active_rows-1) issuing<=0;else issue_row<=issue_row+1;
                    end else issue_block<=issue_block+1;
                end
            end
            if(request_valid && dot_in_ready) accepted_dots<=accepted_dots+1;
            if(out_valid && out_ready) begin
                out_valid<=0;
                if(out_row==active_rows-1) begin busy<=0;done<=1;end
            end
            if(dot_valid && dot_ready) begin
                if(dot_tag[0]) begin
                    out_valid<=1;out_row<=dot_tag[16:1];
                    out_sum<={{(64-ACC_WIDTH){next_sum[ACC_WIDTH-1]}},next_sum};accumulator<=0;
                end else accumulator<=next_sum;
            end
        end
    end
endmodule
`default_nettype wire
