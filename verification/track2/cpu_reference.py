"""Independent integer instruction oracle for specs/track2-cpu-v1.json.

No RTL rail equations or analytical cycle counts are used here.
"""
LIMIT=(3**64-1)//2


def rails(value):
    p=n=0
    for lane in range(64):
        value,d=divmod(value,3)
        if d==2:d=-1;value+=1
        if d==1:p|=1<<lane
        if d==-1:n|=1<<lane
    if value:raise OverflowError("64-trit capacity")
    return p,n


def signed(n,width):
    n &= (1<<width)-1
    return n-(1<<width) if n>>(width-1) else n


def execute(words,initial=None,budget=10000):
    regs=[0]*32
    if initial:
        for k,v in initial.items():regs[k]=v
    memory={};pc=0;trace=[]
    for _ in range(budget):
        ins=words[pc//4] if 0<=pc//4<len(words) else 0x00100073
        op=ins&127;rd=(ins>>7)&31;f3=(ins>>12)&7;a=(ins>>15)&31;b=(ins>>20)&31;f7=ins>>25
        x,y=regs[a],regs[b];value=None;next_pc=pc+4;fault=0;store=None
        if op==0x33 and f3==0 and f7 in (0,32):value=x-y if f7==32 else x+y
        elif op==0x13 and f3==0:value=x+signed(ins>>20,12)
        elif op in (3,0x23) and f3==2:
            imm=signed(ins>>20,12) if op==3 else signed(((ins>>25)<<5)|((ins>>7)&31),12)
            addr=x+imm
            if not 0<=addr<2**32:fault=4
            elif addr%4:fault=5
            elif op==3:value=memory.get(addr,0)
            else:store=(addr,y)
        elif op==0x63 and f3 in (0,1,4,5):
            imm=signed(((ins>>31)<<12)|(((ins>>7)&1)<<11)|(((ins>>25)&63)<<5)|(((ins>>8)&15)<<1),13)
            take={0:x==y,1:x!=y,4:x<y,5:x>=y}[f3]
            if take:next_pc=pc+imm
        elif op==0x6f:
            imm=signed(((ins>>31)<<20)|(((ins>>12)&255)<<12)|(((ins>>20)&1)<<11)|(((ins>>21)&1023)<<1),21)
            value=pc+4;next_pc=(pc+imm)&0xffffffff
        elif op==0x67 and f3==0:
            addr=x+signed(ins>>20,12)
            if not 0<=addr<2**32:fault=4
            value=pc+4;next_pc=addr&~1
        elif op==0x0b and f7==0 and f3 in (1,2,4):
            if f3==1:value=x+y
            elif f3==4:value=-x
            else:
                ap,an=rails(x);bp,bn=rails(y)
                value=((ap&bp)|(an&bn)).bit_count()-((ap&bn)|(an&bp)).bit_count()
        elif ins==0x00100073:fault=1
        else:fault=2
        if not fault and next_pc%4:fault=6
        if not fault and value is not None and not -LIMIT<=value<=LIMIT:fault=7
        if fault:return trace,(pc,ins,fault),memory
        if store:memory[store[0]]=store[1]
        wen=value is not None and rd!=0
        if wen:regs[rd]=value
        trace.append((pc,ins,rd if wen else 0,value if wen else 0,wen))
        pc=next_pc&0xffffffff
    raise RuntimeError("reference did not terminate")


def addi(rd,rs,imm):return ((imm&4095)<<20)|(rs<<15)|(rd<<7)|0x13
def arithmetic(rd,a,b,sub=False):return ((32 if sub else 0)<<25)|(b<<20)|(a<<15)|(rd<<7)|0x33
def load(rd,base,offset):return ((offset&4095)<<20)|(base<<15)|(2<<12)|(rd<<7)|3
def store(rs,base,offset):return ((offset&4095)>>5<<25)|(rs<<20)|(base<<15)|(2<<12)|((offset&31)<<7)|0x23
def branch(a,b,offset,kind=4):
    n=offset&8191
    return ((n>>12)<<31)|(((n>>5)&63)<<25)|(b<<20)|(a<<15)|(kind<<12)|(((n>>1)&15)<<8)|(((n>>11)&1)<<7)|0x63
def jal(rd,offset):
    n=offset&0x1fffff
    return ((n>>20)<<31)|(((n>>1)&1023)<<21)|(((n>>11)&1)<<20)|(((n>>12)&255)<<12)|(rd<<7)|0x6f
