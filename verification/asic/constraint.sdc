# Feasibility target only. No claim of meeting this period before physical STA.
create_clock -name clk -period 10.0 [get_ports clk]
set_clock_uncertainty 0.2 [get_clocks clk]
set_input_delay 1.0 -clock clk [get_ports {in_valid out_ready a_p* a_n* b_p* b_n* in_tag*}]
set_output_delay 1.0 -clock clk [all_outputs]
set_false_path -from [get_ports rst_n]
