# Run from an installed OpenROAD-flow-scripts/flow checkout. TRIUM_ROOT must
# be an absolute path without spaces (use a Linux checkout/container mount).
export DESIGN_NICKNAME = trium_dot_stream
export DESIGN_NAME = xbt_dot_stream
export PLATFORM = sky130hd
export VERILOG_FILES = $(TRIUM_ROOT)/hw/riscv_xbt_extension.sv $(TRIUM_ROOT)/hw/xbt_dot_stream.sv
export SDC_FILE = $(TRIUM_ROOT)/verification/asic/constraint.sdc
export CORE_UTILIZATION = 35
export CORE_ASPECT_RATIO = 1
export CORE_MARGIN = 10
export PLACE_DENSITY_LB_ADDON = 0.2
export TNS_END_PERCENT = 100
