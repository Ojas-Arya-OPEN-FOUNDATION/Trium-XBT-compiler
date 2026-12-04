# Binary ASIC feasibility

The initial block is `xbt_dot_stream`, using binary SKY130HD standard cells.
`config.mk` and `constraint.sdc` provide an ORFS entry point. They are not a
completed physical-design run or a physical-ternary cell library.

Use an installed Linux ORFS/PDK toolchain. The previously reviewed ORFS reference
is commit `202c7fccbce32e86db899c54b0a0f0484f869cc3` (see the repository's chip
research source inventory). Record the actual chosen checkout and platform hashes;
the configuration has not been qualified against that checkout locally. Do not
describe a moving release or an unrecorded PDK as a pinned physical result.

Before marking P5 qualified, retain:

1. Tool/container, ORFS, PDK/standard-cell-library commits and file hashes.
2. Source hash, selected process corner, voltage, temperature, IO loads/delays and
   clock constraints, including reset assumptions.
3. Synthesized and routed netlists, timing checks with extracted parasitics,
   setup/hold violations, unconstrained paths, clock-tree and congestion reports.
4. Cell/die/core area, utilization, routing violations, DRC and LVS results.
5. Activity source and annotated coverage for any power estimate; measured board
   power and ASIC estimates must remain distinct.
6. Remaining foundry, packaging, test, licensing and procurement requirements.

`tools/track2.py asic --liberty PATH` is a smaller pre-layout Liberty/OpenSTA
check. Its pass state cannot substitute for the above physical gates. No files
here authorize fabrication, procurement, or programming a physical device.
