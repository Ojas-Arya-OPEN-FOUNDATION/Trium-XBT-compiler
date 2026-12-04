# RV64 RoCC transport

`XbtRoCCAccelerator.scala` instantiates the tested SystemVerilog adapter with
`ROCC_TRANSPORT=1`. Place the Scala source in the Chipyard generator and copy
`hw/riscv_xbt_extension.sv` and `verification/chipyard/riscv_xbt_rocc_adapter.sv`
to its `src/main/resources/hw/` directory. Apply `WithXbtRoCCAccelerator` to an
RV64 configuration. Chipyard elaboration and Rocket execution still require
validation in the chosen Chipyard version; they have not run in this workspace.

Outer instruction: custom-0 opcode `0x0b`, funct7 zero, funct3 `111` (xd/xs1/xs2
all enabled). The integer value in source register x[rs2] contains the descriptor
`(xbt_funct7 << 3) | xbt_funct3`; bits 63:10 must be zero. x[rs1] provides the
scalar source for UNPACK. Instruction register indices also address the separate
ternary register file. This means software must coordinate descriptor registers
and ternary indices. The standalone CPU instruction encoding is a different ABI.
No existing compiler emission is claimed to target this transport automatically.

Every accepted command returns one registered response to x[rd]. DOT64/PACK243
return scalar results without overwriting tr[rd]; vector operations return their
positive rail and update tr[rd]. Zero remains hardwired. Unsupported commands,
including multi-output BTHA, CSAMAC and BTFA, return zero, leave register state
unchanged, and raise a sticky interrupt until reset. There is no auxiliary-write
convention or memory/DMA interface. A stalled response is stable, and reset cancels
pending work. The raw adapter mode is retained for direct ALU testing.
