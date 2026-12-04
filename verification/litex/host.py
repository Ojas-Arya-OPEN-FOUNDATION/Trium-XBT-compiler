"""Check the real MMIO device through litex_server; never auto-detect a board."""
import argparse
import time


def dot64(read,write,base,ap,an,bp,bn,tag=1,timeout=2):
    if read(base)!=0x58420101:raise RuntimeError('unsupported device ABI')
    if read(base+4)&3:raise RuntimeError('device owned by another command; acknowledge or reset explicitly')
    if (ap&an)|(bp&bn):raise ValueError('invalid rails')
    for offset,value in zip(range(0x20,0x58,8),(ap,an,bp,bn,0,0,0)):
        write(base+offset,value&0xffffffff);write(base+offset+4,(value>>32)&0xffffffff)
    write(base+0x58,0);write(base+8,2);write(base+12,tag);write(base+16,1)
    deadline=time.monotonic()+timeout
    while not (read(base+4)&2):
        if time.monotonic()>deadline:raise TimeoutError('command remains owned; reset explicitly before reuse')
    status=read(base+4)
    if read(base+0x88)!=tag:raise RuntimeError('completion tag mismatch')
    result=read(base+0x80)|(read(base+0x84)<<32)
    write(base+16,2)
    if status&12:raise RuntimeError(f'hardware command status {status>>2}')
    return result-(1<<64) if result>>63 else result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='localhost');parser.add_argument('--port',type=int,default=1234)
    parser.add_argument('--base',type=lambda s:int(s,0),default=0x50000000)
    args=parser.parse_args()
    from litex import RemoteClient
    bus=RemoteClient(host=args.host,port=args.port);bus.open()
    try:
        result=dot64(bus.read,bus.write,args.base,31,0,31,0)
        if result!=5:raise RuntimeError(f'expected 5, got {result}')
        print('PASS physical MMIO DOT64 returned 5; no power or speed claim')
    finally:bus.close()


if __name__=='__main__':main()
