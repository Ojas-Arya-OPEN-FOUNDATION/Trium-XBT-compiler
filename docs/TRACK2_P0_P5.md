# Track 2 implementation through P5

The repository now includes corrected CPU execution, a generated DSP-free decoder,
a pipelined DOT64 stream, checked MMIO/Wishbone and RoCC interfaces, and a packed
projection engine with inferred FPGA block RAM. These are binary implementations
of ternary arithmetic. They are not physical three-level logic.

The phase names below follow `CHIP_HARDWARE_RESEARCH_AND_PLAN.md`. Implementation
and qualification have separate status: P3 and P5 cannot be called physically
complete from RTL simulation or generic synthesis.

| Phase | Delivered implementation | Qualification and remaining work |
|---|---|---|
| P0: contracts | `specs/hardware-profile-v0.1.json`, CPU instruction/memory profile, RoCC ABI; removed misleading power/DRC/Dhrystone claims | Contracts exercised in RTL tests. Compiler emission is not automatically compatible with every transport. |
| P1: RTL verification | Seeded independent integer references, retirement trace comparisons, interface/tail/reset/limit tests, original ALU regression, actual-RTL SAT proof, CI and CTest | Local Icarus/Yosys runs; formal scope is BTHA and decoder, not the entire CPU. |
| P2: registered control | `xbt_dot_stream`, `xbt_mmio`, `xbt_wishbone`; snapshot, tag, completion ownership, all auxiliary results, counters and faults | Tested at RTL interfaces. Two-stage DOT accepts one input each cycle when unstalled. |
| P3: FPGA/control ecosystem | Arty A7-100T autonomous test image, real 8N1 UART packets, Vivado routing script, explicit-port host reader; separate LiteX UARTBone target and host/C MMIO helpers | UART pins and Wishbone simulated; LiteX gateware elaboration and C-helper contract tests pass locally. Yosys resource mapping measured. Vivado routing and physical-board qualification remain external. No board was programmed. |
| P4: specialization | Packed 13-byte/64-lane weights, reused activation storage, synchronous RAM read stage, 2-stage DOT, bounded accumulator and tail masking | Exact projection comparisons, stalls/reset and accumulation limits tested; 3 RAMB18s inferred at default dimensions. No DMA or int8-activation kernel is claimed. |
| P5: ASIC feasibility | Liberty mapping/OpenSTA entry point; SKY130HD OpenROAD-flow-scripts configuration and SDC; explicit result classifications | No PDK/library, OpenSTA or OpenROAD run available locally. No physical area, power, routed timing, DRC, LVS or tapeout qualification is claimed. |

## Design and data flow

```mermaid
flowchart LR
    H[Host or control logic] --> M[MMIO snapshot and completion ownership]
    M --> A[Combinational XBT ALU]
    A --> R[All result and auxiliary rails]
    H --> W[Packed weight RAM]
    H --> X[Reusable activation storage]
    W --> D[13 parallel Base-243 LUT decoders]
    X --> T[Tail masking]
    D --> T
    T --> P[Two-stage elastic DOT64]
    P --> C[Bounded signed accumulator]
    C --> O[Backpressured row results]
```

The standalone CPU and RoCC adapter are separate consumers of the arithmetic
blocks. The projection engine has a load/result interface; it is not automatically
attached to the primitive MMIO register map. The autonomous board image loads its
own deterministic 16×768 test. The LiteX image exposes the primitive MMIO shell
through UARTBone. These are separate FPGA images and UART protocols.

### CPU correctness and limits

Binary immediates and link addresses are converted to balanced ternary; a binary
mask is not a positional ternary value. ADD/SUB/ADDI, four signed branches,
JAL/JALR, rail-cell loads/stores, KSADD, DOT64 and NEG form the supported subset.
Unsupported encodings, invalid operand rails, address/alignment failures and
positional overflow stop through a precise trap. EBREAK terminates without retiring.

Every valid nonfaulting instruction retires once, including branches, stores and
writes to register zero. The trace includes PC, instruction, destination/value and
write enable. Tests compare every retirement and final memory against an independent
Python integer interpreter, with and without instruction/data wait states.

This is **not RV32I or RV64I compliance**. A logical word address advances by four,
but each LW/SW transfers an entire 128-bit dual-rail cell. It is not the byte-memory
ABI required by arbitrary compiled C programs. Scalar multiplication is unsupported
and traps. Trit transition counts are architectural activity counts, not power.

### Arithmetic and storage changes

* DOT64 uses explicit width-bounded population-count trees. The streaming version
  registers partial counts and the final difference, propagates tags, and holds
  outputs stable under backpressure. A full-rate test requires exactly 202 cycles
  for 200 results, including pipeline fill.
* The Base-243 decoder is generated from its 256-entry truth table. All bytes are
  tested and the new LUT is formally equivalent to the retained arithmetic decoder.
  The new mapping uses zero DSP blocks; the old arithmetic module uses five.
* The CPU uses a six-level comparison tree and constant-threshold immediate
  conversion. Address decoding is bounded to 21 relevant trits and checks higher
  trits and range before issuing memory requests. Shift/add avoids DSP multipliers
  for radix conversion.
* Projection memory writes and read registers have clock-only processes; validity
  and loaded flags carry reset state. This permits block-RAM inference. Data is
  inaccessible until loaded after reset, though reset does not physically erase RAM.
* The accumulator width is `clog2(MAX_BLOCKS*64+1)+1`; at 16 blocks its range covers
  ±1024. Outputs are sign-extended to 64 bits. Partial final blocks mask both inputs.

### MMIO, host and firmware

The complete register map is in `specs/hardware-profile-v0.1.json`. The bus is
32-bit, aligned and full-word only. START snapshots the configuration; software
may then prepare another configuration without changing the active computation.
DONE owns the result until ACK. Starting over an owned result returns an error.
All main and auxiliary rails are readable, so half/full-adders do not lose carries.
Errors produce explicit status; unsupported operations do not masquerade as success.

`include/Ternary/Hardware/xbt_mmio.h` is an additive callback-based C helper. The
caller supplies exclusive access and platform bus ordering. It never treats a host
pointer as a DMA address. A timeout retains ownership until explicit recovery.
`verification/litex/host.py` has the equivalent checked DOT transaction over LiteX
RemoteClient. Neither file alters the existing public SDK ABI.

With the versions in `requirements/hardware-litex.txt` installed:

```bash
python -X utf8 -m verification.litex.arty         # generate, without running Vivado
python -X utf8 -m verification.litex.arty --build # build only; does not program
# Program the reviewed image using your board tool, then run litex_server
# with UART transport, the selected port, and generated csr.csv.
python -m verification.litex.host --host localhost --port 1234
```

The target selects A7-100T, 100 MHz, integrated RAM and a CPU-less UARTBone control
bridge. XBT occupies the 256-byte region at `0x50000000`. A processor can use the
same Wishbone peripheral and C helper. Local generation produced Verilog, XDC,
Vivado scripts and a CSR/address map; it did not run physical implementation.
The C helper passed native host tests for signed results, ownership, timeout and
invalid rails; that does not establish embedded firmware execution on a board.

## Reproduce and inspect evidence

```bash
python tools/gen_xbt_decoder.py --check
python -m unittest verification.track2.test_qualification
python tools/track2.py rtl --require-tools
python tools/track2.py formal --require-tools
python tools/track2.py synth --require-tools
```

Reports and full stage logs default to `build/track2/qualification/`. Use `--output`
to keep runs separate. `--modules xbt_dot_stream,xbt_projection_engine` and
`--backends cmos2,xc7` restrict synthesis. Source hashes, tool versions, commands,
return codes and wall times accompany results. Windows automatically discovers
an OSS CAD Suite installation at `tools/.toolchains/oss-cad-suite`.

Missing tools produce `skipped` stages and an overall `incomplete` report;
`--require-tools` makes that a failure for CI. `--ctest` returns 77 only for optional
missing-tool runs. Missing statistics are parser errors, never invented zeros.
Yosys `$scopeinfo` metadata is excluded from hardware cell totals. LUT counts,
flip-flops, DSPs, block RAM and primitive cell counts remain distinct measures.

CMOS-2 synthesis is a generic Boolean mapping. Its topological depth is not delay
in nanoseconds. Flip-flops count as cells, not equivalent two-input gates. Xilinx
mapping uses `-noiopad`; historical tables with I/O buffers or other tool versions
are not directly comparable. The corrected CPU also implements more behavior than
the old CPU, so raw size comparisons cannot establish an optimization percentage.

Current local numerical results are in [`evidence/track2-results.json`](evidence/track2-results.json)
and the [measured results table](evidence/TRACK2_RESULTS.md). The archived summary identifies the source/tool measurements;
build logs and full generated testbenches remain under `build/track2/`.

Additional local checks passed: the original ALU's 280 checks; Verilator lint for
ALU, CPU, MMIO/Wishbone and FPGA tops; seven Python report/packet contract tests;
native C helper tests compiled with Zig 0.17.1; and LiteX gateware generation with
the pinned Python requirements. Full CMake/compiler/SDK regression and the remote
GitHub Actions workflow were not run as part of this hardware change.

## Physical qualification

```bash
python tools/track2.py fpga --require-tools
python tools/track2.py board --port COM5 --require-tools
python tools/track2.py asic --liberty /absolute/path/to/corner.lib --require-tools
```

The FPGA flow targets `xc7a100tcsg324-1`, uses the board's 10 ns oscillator clock,
and produces route, timing, utilization, CDC and DRC reports plus a bitstream. It
requires constrained setup/hold paths and nonnegative slack. Passing this script
does not replace review of unconstrained paths, CDC exceptions, DRC or operating
conditions. It does not program the board automatically. Pin assignments follow
the [Digilent master constraints](https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc).

The autonomous board sends repeated 32-byte little-endian `XBT2` packets: version,
pass flag, rows=16, K=768, measured busy cycles, DOT count=192, checked rows=16,
and XOR checksum. The host requires every field and a nonzero cycle count. A
generic serial device is never identified automatically as a qualified board.
This is a functional self-test, not a power measurement or application benchmark.

The ASIC command maps the stream block with a supplied Liberty file and invokes
OpenSTA, recording the library hash. Its result is **pre-layout only**. For physical
feasibility use the provided OpenROAD-flow-scripts configuration from a Linux
checkout with a path without spaces:

```bash
cd /path/to/OpenROAD-flow-scripts/flow
make DESIGN_CONFIG=/path/to/Trium-XBT-compiler/verification/asic/config.mk \
     TRIUM_ROOT=/path/to/Trium-XBT-compiler
```

Pin the ORFS checkout, SKY130HD platform/PDK revision, tools and operating corner
before using a run as evidence. Archive placement, routed setup/hold, congestion,
area, clock tree, extracted parasitics, DRC/LVS and actual activity-based power
reports. The supplied constraint is a 10 ns target, not an achieved frequency.
The [upstream ORFS configuration convention](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/designs/sky130hd/aes/config.mk)
and [OpenSTA commands](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/search/Search.tcl)
guide these integration files; no completed external run is implied.

No physical power savings, Dhrystone score, full Chipyard boot, routed FPGA closure,
or ASIC signoff has been established by this change. Those are the remaining
qualification gates, not values to substitute with analytical estimates.
