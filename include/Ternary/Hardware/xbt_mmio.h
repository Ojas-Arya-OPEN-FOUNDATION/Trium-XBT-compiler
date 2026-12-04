#ifndef TRIUM_XBT_MMIO_H
#define TRIUM_XBT_MMIO_H
#include <stdint.h>
/* Additive transport helper. Callbacks must implement bus-specific ordering;
 * callers provide exclusive ownership. No host pointer is sent to the device. */
typedef uint32_t (*xbt_read32)(void *context, uint32_t offset);
typedef void (*xbt_write32)(void *context, uint32_t offset, uint32_t value);
typedef struct { void *context; xbt_read32 read; xbt_write32 write; } xbt_device;
typedef struct { uint64_t p,n; } xbt_rails;
/* 0 success, -1 ABI, -2 busy, -3 input, -4 timeout, -5 device/tag failure.
 * Timeout preserves ownership; caller may explicitly reset by writing 4 to 0x10. */
static inline int xbt_mmio_dot64(xbt_device *d, xbt_rails a, xbt_rails b,
                               uint32_t tag, uint32_t poll_limit, int64_t *out) {
    uint64_t words[7]={a.p,a.n,b.p,b.n,0,0,0};
    uint32_t status=0;
    if (!d || !d->read || !d->write || !out) return -3;
    if ((a.p&a.n) || (b.p&b.n)) return -3;
    if (d->read(d->context,0)!=UINT32_C(0x58420101)) return -1;
    if (d->read(d->context,4)&3) return -2;
    for (unsigned i=0;i<7;i++) {
        d->write(d->context,0x20+i*8,(uint32_t)words[i]);
        d->write(d->context,0x24+i*8,(uint32_t)(words[i]>>32));
    }
    d->write(d->context,0x58,0); d->write(d->context,8,2);
    d->write(d->context,12,tag); d->write(d->context,16,1);
    for (uint32_t i=0;i<poll_limit;i++) { status=d->read(d->context,4); if(status&2) break; }
    if (!(status&2)) return -4;
    if (d->read(d->context,0x88)!=tag) return -5;
    uint64_t bits=d->read(d->context,0x80);
    bits|=(uint64_t)d->read(d->context,0x84)<<32;
    d->write(d->context,16,2);
    if (status&12) return -5;
    /* DOT64 is bounded [-64,64], avoiding implementation-defined uint64 casts. */
    *out=(bits>>63)?-(int64_t)((~bits)+1):(int64_t)bits;
    return 0;
}
#endif
