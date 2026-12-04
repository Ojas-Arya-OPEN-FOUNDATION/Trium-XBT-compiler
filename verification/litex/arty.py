"""Generate an Arty A7-100T UARTBone SoC with an XBT Wishbone peripheral."""
import argparse
from pathlib import Path

BASE=0x50000000


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true',help='Run Vivado after generation')
    parser.add_argument('--output-dir',default='build/track2/litex')
    args=parser.parse_args()
    from migen import Module,Instance,ClockSignal,ResetSignal
    from litex.soc.interconnect import wishbone
    from litex.soc.integration.soc import SoCRegion
    from litex.soc.integration.builder import Builder
    from litex_boards.targets.digilent_arty import BaseSoC

    class Peripheral(Module):
        def __init__(self,platform):
            self.bus=bus=wishbone.Interface(data_width=32,adr_width=30,addressing='word')
            root=Path(__file__).resolve().parents[2]
            for name in ('riscv_xbt_extension.sv','xbt_mmio.sv','xbt_wishbone.sv'):
                platform.add_source(str(root/'hw'/name))
            self.specials+=Instance('xbt_wishbone',i_clk=ClockSignal(),i_rst_n=~ResetSignal(),
                i_cyc=bus.cyc,i_stb=bus.stb,i_we=bus.we,i_adr=bus.adr,i_dat_w=bus.dat_w,
                i_sel=bus.sel,i_cti=bus.cti,o_ack=bus.ack,o_err=bus.err,o_dat_r=bus.dat_r)

    soc=BaseSoC(variant='a7-100',toolchain='vivado',sys_clk_freq=100e6,
                cpu_type=None,integrated_main_ram_size=8192,with_uart=False)
    soc.submodules.xbt=peripheral=Peripheral(soc.platform)
    soc.bus.add_slave('xbt',peripheral.bus,SoCRegion(origin=BASE,size=0x100,cached=False))
    soc.add_uartbone(baudrate=115200)
    builder=Builder(soc,output_dir=args.output_dir,compile_software=False,
                    csr_csv=str(Path(args.output_dir)/'csr.csv'))
    builder.build(run=args.build)


if __name__=='__main__':main()
