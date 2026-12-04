module xbt_formal(input [63:0] ap,an,bp,bn,input [7:0] packed_byte);
    wire [63:0] sp,sn,cp,cn,lp,ln,rp,rn;
    xbt_btha64 halfadder(ap,an,bp,bn,sp,sn,cp,cn);
    xbt_base243_decoder lut(packed_byte,lp,ln);
    xbt_base243_decoder_arithmetic arithmetic(packed_byte,rp,rn);
    always @* begin
        assert(lp==rp && ln==rn);
        assert((lp&ln)==0);
        if((ap&an)==0 && (bp&bn)==0) begin
            assert((sp&sn)==0 && (cp&cn)==0);
        end
    end
    genvar i;
    generate for(i=0;i<64;i=i+1) begin: identity
        wire signed [3:0] a=$signed({3'b0,ap[i]})-$signed({3'b0,an[i]});
        wire signed [3:0] b=$signed({3'b0,bp[i]})-$signed({3'b0,bn[i]});
        wire signed [3:0] s=$signed({3'b0,sp[i]})-$signed({3'b0,sn[i]});
        wire signed [3:0] c=$signed({3'b0,cp[i]})-$signed({3'b0,cn[i]});
        always @* if((ap&an)==0 && (bp&bn)==0) assert(a+b==s+4'sd3*c);
    end endgenerate
endmodule
