#include "Ternary/Hardware/xbt_mmio.h"
#include <assert.h>
#include <string.h>
typedef struct { uint32_t reg[64]; int timeout; unsigned starts; } model;
static uint32_t read32(void *ctx,uint32_t off) { return ((model *)ctx)->reg[off/4]; }
static void write32(void *ctx,uint32_t off,uint32_t value) {
    model *m=(model *)ctx;
    if(off==16 && value==1) {
        m->starts++;
        m->reg[1]=m->timeout?1:2;
        m->reg[0x88/4]=m->reg[3];
        /* Deliberately negative completion verifies signed host decoding. */
        m->reg[0x80/4]=UINT32_C(0xfffffffb);m->reg[0x84/4]=UINT32_MAX;
    } else if(off==16 && value==2) m->reg[1]=0;
    else m->reg[off/4]=value;
}
int main(void) {
    model m;memset(&m,0,sizeof(m));m.reg[0]=UINT32_C(0x58420101);
    xbt_device d={&m,read32,write32};xbt_rails a={31,0},b={0,31};int64_t out=0;
    assert(xbt_mmio_dot64(&d,a,b,7,10,&out)==0 && out==-5);
    assert(m.starts==1 && m.reg[1]==0 && m.reg[0x20/4]==31 && m.reg[0x38/4]==31);
    m.reg[1]=2;assert(xbt_mmio_dot64(&d,a,b,8,10,&out)==-2 && m.starts==1);
    m.reg[1]=0;m.timeout=1;
    assert(xbt_mmio_dot64(&d,a,b,8,2,&out)==-4 && m.reg[1]==1);
    a.n=1;assert(xbt_mmio_dot64(&d,a,b,9,10,&out)==-3);
    return 0;
}
