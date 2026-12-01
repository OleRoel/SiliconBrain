# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# TRDB-D5M bring-up test (hw/cam/rtl/cam_test_top.vhd)
create_clock -name clk50  -period 20.000 [get_ports {CLOCK1_50}]
# PIXCLK = XCLKIN = 25 MHz (sensor PLL off); constrained for the 96 MHz sensor maximum.
create_clock -name pixclk -period 10.416 [get_ports {D5M_PIXCLK}]
set_clock_groups -asynchronous -group {clk50} -group {pixclk}
derive_clock_uncertainty

# Slow static I/O; video inputs are only used for frame statistics here.
set_false_path -from [get_ports {KEY[*] SW[*]}]
set_false_path -to   [get_ports {LEDR[*] D5M_XCLKIN D5M_RESET_N D5M_TRIGGER D5M_SCLK D5M_SDATA}]
set_false_path -from [get_ports {D5M_SDATA D5M_D[*] D5M_FVAL D5M_LVAL}]
