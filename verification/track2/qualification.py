"""Measured synthesis and explicit external qualification gates."""
from __future__ import annotations
import hashlib
import json
import re
import struct
import time
from pathlib import Path
from tools.track2 import ROOT,run,tool

SOURCES=['hw/riscv_xbt_extension.sv','hw/trium_cpu_core.sv','hw/xbt_dot_stream.sv',
         'hw/xbt_projection_engine.sv','hw/xbt_uart_tx.sv','hw/fpga_arty_a7_top.sv','hw/xbt_mmio.sv']
MODULES=['xbt_btha64','xbt_kogge_stone_adder64_v2','xbt_brent_kung_adder64',
         'xbt_planar_dot64','xbt_base243_decoder_arithmetic','xbt_base243_decoder',
         'riscv_xbt_alu_ks','riscv_xbt_alu_bk','xbt_dot_stream','xbt_projection_engine','trium_cpu_core','xbt_mmio']


def quote(path):
    return '"'+str(path).replace('\\','/')+'"'


def extract_stat(log):
    """Read stat -json from stdout; old Yosys tee treats filename quotes literally."""
    reports=[]
    for match in re.finditer(r'^\s*\{',log,re.M):
        try:
            obj,_=json.JSONDecoder().raw_decode(log[match.start():].lstrip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj,dict) and 'modules' in obj:
            reports.append(obj)
    if len(reports)!=1:
        raise ValueError('expected exactly one Yosys JSON statistics report')
    return reports[0]


def parse_stat(path,top):
    obj=json.loads(Path(path).read_text())
    mod=obj['modules'].get('\\'+top,obj['modules'].get(top))
    if mod is None:raise ValueError(f'missing module {top}')
    cells=mod['num_cells_by_type'];total=mod['num_cells']
    if not isinstance(cells,dict) or not isinstance(total,int) or total<=0:
        raise ValueError('empty or malformed synthesized design')
    if sum(cells.values())!=total:raise ValueError('inconsistent cell totals')
    physical={c:n for c,n in cells.items() if c!='$scopeinfo'}
    return {'cells':sum(physical.values()),'cell_types':physical,'raw_yosys_cells':total}


def synth(args,env):
    exe=tool('yosys',env)
    if not exe:return [{'name':'synth','status':'skipped','reason':'yosys_missing'}]
    results=[]
    modules=args.modules.split(',') if args.modules else MODULES
    if any(m not in MODULES for m in modules):raise ValueError('Unknown synthesis module')
    for name in modules:
        top='riscv_xbt_alu' if name.startswith('riscv_xbt_alu_') else name
        for backend in args.backends.split(','):
            if backend not in ('cmos2','xc7'):raise ValueError('Unknown synthesis backend')
            stem=args.output/f'{name}-{backend}';stats=stem.with_suffix('.stats.json')
            script='read_verilog -sv '+' '.join(quote(ROOT/s) for s in SOURCES)+'\n'
            if name.startswith('riscv_xbt_alu_'):
                script+=f'chparam -set USE_BRENT_KUNG {int(name.endswith("_bk"))} {top}\n'
            if backend=='cmos2':
                script+=f'synth -top {top} -flatten -noabc\nabc -g cmos2\nopt_clean\n'
            else:script+=f'synth_xilinx -top {top} -family xc7 -flatten -noiopad\n'
            script+='check -assert\nstat -json\n'
            if backend=='cmos2':script+='ltp -noff\n'
            script_path=stem.with_suffix('.ys');script_path.write_text(script)
            command=[exe,'-T','-s',script_path]
            code,data,seconds=run(command,stem.with_suffix('.log'),env,timeout=900)
            entry={'name':name,'backend':backend,'status':'fail','command':list(map(str,command)),
                   'seconds':seconds,'returncode':code,'log':str(stem.with_suffix('.log'))}
            if code==0:
                try:
                    stats.write_text(json.dumps(extract_stat(data),indent=2),encoding='utf-8')
                    entry.update(parse_stat(stats,top))
                    if backend=='cmos2':
                        entry['sequential_cells']=sum(n for c,n in entry['cell_types'].items() if c.startswith(('$_DFF','$_SDFF','$_DLATCH')))
                        entry['combinational_cells']=entry['cells']-entry['sequential_cells']
                        paths=re.findall(r'longest topological path.*?length=(\d+)',data,re.I)
                        if not paths:raise ValueError('missing topological path measurement')
                        entry['topological_depth']=int(paths[-1])
                        entry['depth_is_timing']=False
                    else:
                        cells=entry['cell_types']
                        entry.update(luts=sum(n for c,n in cells.items() if re.fullmatch(r'LUT[1-6]',c)),
                                     flip_flops=sum(n for c,n in cells.items() if c.startswith(('FDRE','FDSE','FDCE','FDPE'))),
                                     dsp48=sum(n for c,n in cells.items() if c.startswith('DSP48')),
                                     block_ram=sum(n for c,n in cells.items() if c.startswith('RAMB')))
                    entry['status']='pass'
                except (KeyError,ValueError,TypeError) as e:entry['reason']=str(e)
            else:entry['log_tail']=data[-2000:]
            results.append(entry);print(name,backend,entry['status'],flush=True)
    return results


def formal(args,env):
    exe=tool('yosys',env)
    if not exe:return [{'name':'formal','status':'skipped','reason':'yosys_missing'}]
    script=args.output/'formal.ys'
    _,help_text,_=run([exe,'-p','help chformal'],args.output/'formal-capabilities.log',env)
    lower='chformal -lower\n' if '-lower' in help_text else ''
    script.write_text('read_verilog -formal -sv '+quote(ROOT/'hw/riscv_xbt_extension.sv')+' '+
        quote(ROOT/'verification/track2/formal.sv')+'\nprep -top xbt_formal -flatten\n'
        +lower+'sat -verify -prove-asserts -show-inputs -show-outputs\n')
    code,data,seconds=run([exe,'-s',script],args.output/'formal.log',env,300)
    return [{'name':'rtl_combinational_proof','status':'pass' if code==0 and 'SUCCESS' in data else 'fail',
             'seconds':seconds,'returncode':code,'scope':'BTHA identity/exclusion and decoder equivalence; not CPU or stream proof'}]


def fpga(args,env):
    exe=tool('vivado',env)
    if not exe:return [{'name':'routed_fpga','status':'skipped','reason':'vivado_missing'}]
    if args.part!='xc7a100tcsg324-1':return [{'name':'routed_fpga','status':'fail','reason':'pinout_requires_arty_a7_100t'}]
    env=env.copy();env.update(TRIUM_ROOT=ROOT.as_posix(),TRIUM_OUT=args.output.as_posix(),
                              TRIUM_PART=args.part,TRIUM_CLOCK_NS=str(args.clock_ns))
    command=[exe,'-mode','batch','-source',ROOT/'hw/track2_fpga.tcl','-log',args.output/'vivado.log','-journal',args.output/'vivado.jou']
    code,data,seconds=run(command,args.output/'fpga.log',env,timeout=7200)
    entry={'name':'routed_fpga','status':'fail','part':args.part,'clock_ns':args.clock_ns,
           'seconds':seconds,'command':list(map(str,command)),'returncode':code}
    bit=args.output/'trium_xbt.bit';timing=args.output/'timing.json'
    if code==0 and 'TRACK2_FPGA_PASS' in data and bit.is_file() and timing.is_file():
        entry.update(json.loads(timing.read_text()))
        entry['bitstream_sha256']=hashlib.sha256(bit.read_bytes()).hexdigest()
        # Timing/CDC/DRC report review is a separate sign-off, not silently certified here.
        entry.update(status='pass',qualification='routed_setup_hold_only',signoff_review_required=True)
    return [entry]


def asic(args,env):
    if not args.liberty:return [{'name':'asic_pre_layout','status':'skipped','reason':'technology_liberty_required'}]
    lib=args.liberty.resolve()
    if not lib.is_file():return [{'name':'asic_pre_layout','status':'fail','reason':'liberty_not_found'}]
    yosys=tool('yosys',env);sta=tool('sta',env)
    if not yosys or not sta:return [{'name':'asic_pre_layout','status':'skipped','reason':'yosys_or_opensta_missing'}]
    netlist=args.output/'mapped.v';stats=args.output/'asic.stats.json'
    ys=args.output/'asic.ys'
    ys.write_text('read_verilog -sv '+ ' '.join(quote(ROOT/s) for s in SOURCES[:4])+f'\nsynth -top xbt_dot_stream -flatten -noabc\ndfflibmap -liberty {quote(lib)}\nabc -liberty {quote(lib)}\nclean\ntee -o {quote(stats)} stat -liberty {quote(lib)} -json\nwrite_verilog -noattr -noexpr {quote(netlist)}\n')
    code,_,seconds=run([yosys,'-s',ys],args.output/'asic-synth.log',env,900)
    entry={'name':'asic_pre_layout','status':'fail','library_sha256':hashlib.sha256(lib.read_bytes()).hexdigest(),'synth_seconds':seconds}
    if code:return [entry]
    script=args.output/'sta.tcl'
    script.write_text(f'read_liberty {{{lib.as_posix()}}}\nread_verilog {{{netlist.as_posix()}}}\nlink_design xbt_dot_stream\ncreate_clock -name clk -period {args.clock_ns} [get_ports clk]\nset_input_delay 1 -clock clk [get_ports {{in_valid out_ready a_p* a_n* b_p* b_n* in_tag*}}]\nset_output_delay 1 -clock clk [all_outputs]\nset_false_path -from [get_ports rst_n]\ncheck_setup -verbose\nreport_checks -path_delay min_max\nreport_worst_slack -max\nreport_worst_slack -min\nexit\n')
    code,data,seconds=run([sta,'-exit',script],args.output/'sta.log',env,300)
    slacks=re.findall(r'worst slack\s+(-?[\d.]+)',data,re.I)
    entry.update(sta_seconds=seconds,qualification='pre_layout_only',clock_ns=args.clock_ns)
    if code==0 and len(slacks)==2 and not re.search(r'Error:|unconstrained|not found',data,re.I):
        entry.update(setup_slack_ns=float(slacks[0]),hold_slack_ns=float(slacks[1]))
        if min(map(float,slacks))>=0:entry['status']='pass'
    return [entry]


def decode_packet(packet):
    if len(packet)!=32 or packet[:4]!=b'XBT2':raise ValueError('packet framing')
    checksum=0
    for byte in packet:checksum^=byte
    if checksum:raise ValueError('packet checksum')
    version,passed,rows,k=struct.unpack_from('<BBHH',packet,4)
    cycles,dots,checked=struct.unpack_from('<QQH',packet,12)
    if (version,passed,rows,k,dots,checked)!=(1,1,16,768,192,16) or cycles<=0:
        raise ValueError('self-test failed or incompatible workload')
    return {'rows':rows,'k':k,'cycles':cycles,'dot64_operations':dots,'checked_rows':checked}


def board(args,env):
    if not args.port:return [{'name':'board','status':'skipped','reason':'explicit_serial_port_required'}]
    try:import serial
    except ImportError:return [{'name':'board','status':'skipped','reason':'pyserial_missing'}]
    entry={'name':'board','status':'fail','port':args.port,'qualification':'uart_self_test_only'}
    try:
        with serial.Serial(args.port,115200,timeout=0.25) as stream:
            data=b'';deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                data+=stream.read(64)
                while b'XBT2' in data:
                    start=data.index(b'XBT2');data=data[start:]
                    if len(data)<32:break
                    try:entry.update(decode_packet(data[:32]),status='pass');return [entry]
                    except ValueError: data=data[1:]
                data=data[-128:]
        entry['reason']='no_valid_self_test_packet'
    except (OSError,serial.SerialException) as e:entry['reason']=str(e)
    return [entry]


def qualify(args,env):
    return {'synth':synth,'formal':formal,'fpga':fpga,'asic':asic,'board':board}[args.action](args,env)
