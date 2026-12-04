#!/usr/bin/env python3
"""Reproducible RTL tests and physical qualification entry point (no fake metrics)."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from verification.track2.rtl_tests import cpu_programs,cpu_tb,primitive_tb,stream_tb,projection_tb
from verification.track2.integration_tests import fpga_tb,rocc_tb
from verification.track2.mmio_test import mmio_tb,wishbone_tb


def environment():
    env=os.environ.copy()
    suite=ROOT/'tools/.toolchains/oss-cad-suite'
    if suite.is_dir():env['PATH']=os.pathsep.join([str(suite/'bin'),str(suite/'lib'),env.get('PATH','')])
    return env


def tool(name,env):
    return shutil.which(name,path=env['PATH'])


def run(command,log,env,timeout=180):
    start=time.monotonic()
    try:
        result=subprocess.run([str(x) for x in command],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
        data=result.stdout.decode(errors='replace');code=result.returncode
    except subprocess.TimeoutExpired as e:
        data=(e.stdout or b'').decode(errors='replace')+'\nTIMEOUT';code=124
    except OSError as e:
        data=str(e);code=127
    log.parent.mkdir(parents=True,exist_ok=True);log.write_text(data,encoding='utf-8')
    return code,data,round(time.monotonic()-start,3)


def provenance(env):
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in
             ('hw','verification/track2','verification/chipyard','verification/litex','verification/asic','include/Ternary/Hardware','specs')
             for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
    for relative in ('tools/track2.py','tools/gen_xbt_decoder.py','requirements/hardware-litex.txt'):
        sources[relative]=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    versions={}
    for name in ('iverilog','vvp','yosys'):
        exe=tool(name,env)
        if exe:
            r=subprocess.run([exe,'-V'],env=env,capture_output=True,timeout=30)
            versions[name]={'path':exe,'version':(r.stdout+r.stderr).decode(errors='replace').splitlines()[:3]}
    return {'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'commit':commit,
            'dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),'source_sha256':sources,'tools':versions}


def rtl(output,env):
    compiler=tool('iverilog',env);runtime=tool('vvp',env)
    if not compiler or not runtime:return [{'name':'rtl','status':'skipped','reason':'iverilog_or_vvp_missing'}]
    sources=['hw/riscv_xbt_extension.sv','hw/trium_cpu_core.sv','hw/xbt_dot_stream.sv','hw/xbt_projection_engine.sv',
             'hw/xbt_uart_tx.sv','hw/fpga_arty_a7_top.sv','hw/xbt_mmio.sv','hw/xbt_wishbone.sv','verification/chipyard/riscv_xbt_rocc_adapter.sv']
    tests={'primitives':primitive_tb(),'stream':stream_tb(),'projection':projection_tb(),'fpga_uart':fpga_tb(),
           'rocc':rocc_tb(),'rocc_transport':rocc_tb(True),'stream_full_rate':stream_tb(False),
           'projection_positive':projection_tb(1,1,64,1,False),
           'projection_negative_tail':projection_tb(2,1,1,-1),
           'projection_accumulator_limit':projection_tb(1,16,64,-1,False),
           'projection_reset':projection_tb(reset_during=True),'mmio':mmio_tb(),'wishbone':wishbone_tb()}
    for name,(words,initial) in cpu_programs().items():
        for wait in (False,True):tests[f'{name}_wait{int(wait)}']=cpu_tb(words,initial,wait)
    results=[]
    for name,text in tests.items():
        tb=output/f'{name}.sv';tb.write_text(text)
        image=output/f'{name}.vvp'
        command=[compiler,'-g2012','-s','tb','-o',image,*sources,tb]
        code,data,seconds=run(command,output/f'{name}-compile.log',env)
        entry={'name':name,'status':'fail','compile_command':list(map(str,command)),'compile_seconds':seconds}
        if code==0:
            code,data,seconds=run([runtime,image],output/f'{name}-run.log',env)
            entry.update(simulator_seconds=seconds,returncode=code,completion=[x for x in data.splitlines() if x.startswith('TRACK2_PASS')])
            if code==0 and entry['completion']:entry['status']='pass'
        else:entry['returncode']=code
        entry['log_tail']=data[-2000:];results.append(entry)
        print(name,entry['status'],flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['rtl','formal','synth','fpga','asic','board'])
    parser.add_argument('--output',type=Path,default=ROOT/'build/track2/qualification')
    parser.add_argument('--require-tools',action='store_true')
    parser.add_argument('--part',default='xc7a100tcsg324-1')
    parser.add_argument('--clock-ns',type=float,default=10.0)
    parser.add_argument('--liberty',type=Path)
    parser.add_argument('--port')
    parser.add_argument('--modules',help='comma-separated synthesis modules; default all')
    parser.add_argument('--backends',default='cmos2,xc7')
    parser.add_argument('--ctest',action='store_true')
    args=parser.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    env=environment()
    run_provenance=provenance(env)
    if args.action=='rtl':results=rtl(args.output,env)
    else:
        from verification.track2.qualification import qualify
        results=qualify(args,env)
    status='fail' if any(r['status']=='fail' for r in results) else 'incomplete' if not results or any(r['status']=='skipped' for r in results) else 'pass'
    after=provenance(env)['source_sha256']
    changed=[p for p in set(after)|set(run_provenance['source_sha256']) if after.get(p)!=run_provenance['source_sha256'].get(p)]
    if changed and status=='pass':status='incomplete'
    report={'schema_version':2,'action':args.action,'status':status,'provenance':run_provenance,
            'sources_changed_during_run':sorted(changed),'results':results}
    report_path=args.output/f'{args.action}.json';report_path.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{status}: {report_path}',flush=True)
    return 1 if status=='fail' or (args.require_tools and status!='pass') else 77 if args.ctest and status=='incomplete' else 0


if __name__=='__main__':raise SystemExit(main())
