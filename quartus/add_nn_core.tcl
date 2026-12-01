# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# qsys-script: add the Clash-generated nn_core to the Terasic DE25-Nano GHRD.
#
#   subsys_hps.lwhps2fpga (AXI)  -> nn_core_0.s0   at 0x0100_0000
#   clk_100.out_clk              -> nn_core_0.clock (100 MHz, same as the bridge)
#   rst_in.out_reset             -> nn_core_0.reset
#
# HPS physical address = LWH2F base 0x2000_0000 + 0x0100_0000 = 0x2100_0000.
# The existing GHRD peripherals (sysid, LEDs, ...) live behind pb_cpu_0 in
# the lowest 1 MiB, so this slot is free.
package require qsys

load_system qsys_top.qsys

if {[lsearch [get_instances] nn_core_0] >= 0} {
  remove_instance nn_core_0
}
add_instance nn_core_0 nn_core
add_connection clk_100.out_clk nn_core_0.clock
add_connection rst_in.out_reset nn_core_0.reset
add_connection subsys_hps.lwhps2fpga nn_core_0.s0
set_connection_parameter_value subsys_hps.lwhps2fpga/nn_core_0.s0 baseAddress 0x01000000

save_system qsys_top.qsys
