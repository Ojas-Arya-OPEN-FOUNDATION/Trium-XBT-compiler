# Measured Track 2 results

Yosys 0.71+185 (git sha1 0511be530, Release, GNU /usr/bin/x86_64-w64-mingw32-g++ 15.2.1)

RTL: **31 passing testbenches**. Formal: BTHA identity/rail validity and decoder equivalence.

Generic CMOS-2 cells include registers. Depth excludes flip-flops and is not timing in ns.
FPGA mapping uses `-noiopad`; LUT counts exclude MUXF, carry and memory primitives.

| Module | CMOS cells | Depth | LUTs | FFs | DSP48 | RAMB18/36 count |
|---|---:|---:|---:|---:|---:|---:|
| xbt_btha64 | 768 | 5 | 256 | 0 | 0 | 0 |
| xbt_kogge_stone_adder64_v2 | 8695 | 30 | 3003 | 0 | 0 | 0 |
| xbt_brent_kung_adder64 | 3656 | 44 | 1069 | 0 | 0 | 0 |
| xbt_planar_dot64 | 2198 | 58 | 339 | 0 | 0 | 0 |
| xbt_base243_decoder_arithmetic | 768 | 29 | 62 | 0 | 5 | 0 |
| xbt_base243_decoder | 318 | 15 | 47 | 0 | 0 | 0 |
| riscv_xbt_alu_ks | 19764 | 60 | 5324 | 0 | 0 | 0 |
| riscv_xbt_alu_bk | 15117 | 60 | 3570 | 0 | 0 | 0 |
| xbt_dot_stream | 2166 | 36 | 344 | 50 | 0 | 0 |
| xbt_projection_engine | 127478 | 65 | 2333 | 794 | 0 | 3 |
| trium_cpu_core | 64080 | 390 | 10705 | 5174 | 0 | 0 |
| xbt_mmio | 24916 | 67 | 4757 | 1458 | 0 | 0 |

Observed RTL workloads:

* `projection`: TRACK2_PASS projection rows=5 dots=15 cycles=26.
* `fpga_uart`: TRACK2_PASS fpga serial packets=2 rows=16 K=768 dots=192.
* `stream_full_rate`: TRACK2_PASS stream responses=200 cycles=202.
* `projection_accumulator_limit`: TRACK2_PASS projection rows=1 dots=16 cycles=20.
* `cpu_trace_wait0`: TRACK2_PASS cpu trace=195 cycles=222.
* `cpu_trace_wait1`: TRACK2_PASS cpu trace=195 cycles=581.

External gates:

* fpga: **skipped** — vivado_missing.
* asic: **skipped** — technology_liberty_required.
* board: **skipped** — explicit_serial_port_required.

The CPU has a long generic combinational path (conversion/address logic). No CPU clock frequency is claimed.
The projection CMOS mapping expands memory into generic cells; it is not an SRAM-macro ASIC area estimate.
Additional lint, original-ALU, LiteX-generation and C-helper checks are documented separately in the implementation report.

See [implementation and limits](../TRACK2_P0_P5.md) and [machine-readable evidence](track2-results.json).
