# Vivado batch implementation for the exact Arty A7-100T device.
set root $::env(TRIUM_ROOT)
set out $::env(TRIUM_OUT)
if {$::env(TRIUM_CLOCK_NS) != 10.0} {error "Arty oscillator is 100 MHz; clock conversion requires an MMCM"}
foreach src {riscv_xbt_extension.sv xbt_dot_stream.sv xbt_projection_engine.sv xbt_uart_tx.sv fpga_arty_a7_top.sv} {
    read_verilog -sv "$root/hw/$src"
}
read_xdc "$root/hw/arty_a7_100mhz.xdc"
synth_design -top fpga_arty_a7_top -part $::env(TRIUM_PART)
opt_design
place_design
phys_opt_design
route_design
report_route_status -file "$out/route.rpt"
report_timing_summary -delay_type min_max -report_unconstrained -file "$out/timing.rpt"
report_utilization -hierarchical -file "$out/utilization.rpt"
report_drc -file "$out/drc.rpt"
report_cdc -file "$out/cdc.rpt"
check_timing -verbose -file "$out/check_timing.rpt"
write_checkpoint -force "$out/routed.dcp"
set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup]==0 || [llength $hold]==0} {error "Missing constrained timing paths"}
set wns [get_property SLACK $setup]
set whs [get_property SLACK $hold]
set f [open "$out/timing.json" w]
puts $f "{\"setup_slack_ns\":$wns,\"hold_slack_ns\":$whs}"
close $f
if {$wns<0 || $whs<0} {error "Timing failed"}
write_bitstream -force "$out/trium_xbt.bit"
puts TRACK2_FPGA_PASS
