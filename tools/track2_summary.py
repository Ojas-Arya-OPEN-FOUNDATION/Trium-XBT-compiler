#!/usr/bin/env python3
"""Archive a compact, measured Track 2 report from completed qualification runs."""
import argparse
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=root/'build/track2/final')
    parser.add_argument('--output',type=Path,default=root/'docs/evidence')
    args=parser.parse_args();reports={}
    for name in ('rtl','formal','synth','fpga','asic','board'):
        reports[name]=json.loads((args.input/f'{name}.json').read_text())
    for name in ('rtl','formal','synth'):
        if reports[name]['status']!='pass':raise SystemExit(f'{name} has not passed; refusing a passing summary')
    evidence={'classification':'RTL, scoped formal and synthesis; external qualification separate',
              'provenance':reports['rtl']['provenance'],
              'synthesis_tool':reports['synth']['provenance']['tools']['yosys'],
              'rtl':[{'name':r['name'],'status':r['status'],'completion':r['completion']} for r in reports['rtl']['results']],
              'formal':reports['formal']['results'],
              'synthesis':[{k:v for k,v in r.items() if k not in ('command','log','log_tail')} for r in reports['synth']['results']],
              'external':{n:reports[n]['results'] for n in ('fpga','asic','board')}}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'track2-results.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    modules={}
    for result in evidence['synthesis']:modules.setdefault(result['name'],{})[result['backend']]=result
    lines=['# Measured Track 2 results','',
           evidence['synthesis_tool']['version'][0],
           '',f"RTL: **{len(evidence['rtl'])} passing testbenches**. Formal: BTHA identity/rail validity and decoder equivalence.",
           '','Generic CMOS-2 cells include registers. Depth excludes flip-flops and is not timing in ns.',
           'FPGA mapping uses `-noiopad`; LUT counts exclude MUXF, carry and memory primitives.',
           '', '| Module | CMOS cells | Depth | LUTs | FFs | DSP48 | RAMB18/36 count |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,backends in modules.items():
        c=backends.get('cmos2',{});f=backends.get('xc7',{})
        values=[c.get('cells'),c.get('topological_depth'),f.get('luts'),f.get('flip_flops'),f.get('dsp48'),f.get('block_ram')]
        lines.append('| '+name+' | '+' | '.join(str(v) if v is not None else 'not measured' for v in values)+' |')
    lines+=['','Observed RTL workloads:','']
    for row in evidence['rtl']:
        if row['name'] in ('stream_full_rate','projection','projection_accumulator_limit','cpu_trace_wait0','cpu_trace_wait1','fpga_uart'):
            lines.append('* `'+row['name']+'`: '+ '; '.join(row['completion'])+'.')
    lines+=['','External gates:','']
    for name,results in evidence['external'].items():
        for row in results:lines.append(f"* {name}: **{row['status']}** — {row.get('reason',row.get('qualification',''))}.")
    lines+=['','The CPU has a long generic combinational path (conversion/address logic). No CPU clock frequency is claimed.',
            'The projection CMOS mapping expands memory into generic cells; it is not an SRAM-macro ASIC area estimate.',
            'Additional lint, original-ALU, LiteX-generation and C-helper checks are documented separately in the implementation report.',
            '', 'See [implementation and limits](../TRACK2_P0_P5.md) and [machine-readable evidence](track2-results.json).','']
    (args.output/'TRACK2_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(args.output/'TRACK2_RESULTS.md')


if __name__=='__main__':main()
