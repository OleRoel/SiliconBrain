# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# qsys-script (build_ghrd.sh with CLK_MHZ): another frequency for the GHRD's system clock.
# The caller defines pll_ip (absolute path of pll.ip) and clk_mhz with --cmd.
package require qsys

load_system $pll_ip
set_instance_parameter_value iopll_0 gui_output_clock_frequency0 $clk_mhz.0
save_system $pll_ip
