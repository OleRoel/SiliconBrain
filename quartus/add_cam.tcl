# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# qsys-script: add the TRDB-D5M camera pipeline with HDMI preview
# (hw/cam/ip/cam_nn_hw.tcl) and its video PLL to qsys_top, after
# add_nn_core.tcl.
#
#   subsys_hps.lwhps2fpga (AXI) -> cam_0.s0      at 0x0101_0000 (HPS 0x2101_0000)
#   cam_0.m0                    -> nn_core_0.s0  at 0x0000; Platform Designer
#                                  arbitrates it with the HPS bridge
#   clk_100.out_clk / rst_in.out_reset -> cam_0 (100 MHz, like nn_core)
#   cam_0.d5m                   -> exported conduit cam_d5m (GPIO1, golden_top.v)
#   cam_0.hdmi                  -> exported conduit cam_hdmi (ADV7513)
#   hdmi_pll (I/O PLL, refclk exported as hdmi_refclk = CLOCK0_50, reset
#   exported as hdmi_pll_reset):
#     outclk0 25.2 MHz      -> cam_0.video_clock (640x480 @ 60 Hz, CEA-861 VIC 1)
#     outclk1 25.2 MHz 180° -> exported as hdmi_tx_clk = HDMI_TX_CLK, so the
#                              ADV7513 samples in the middle of each pixel
#   CLOCK0_50 and HDMI_TX_CLK are in the same HSIO bank (2A), like in
#   Terasic's HDMI_TX demo.
package require qsys

load_system qsys_top.qsys

foreach inst {cam_0 hdmi_pll} {
  if {[lsearch [get_instances] $inst] >= 0} {
    remove_instance $inst
  }
}
foreach ifc {cam_d5m cam_hdmi hdmi_refclk hdmi_pll_reset hdmi_tx_clk} {
  if {[lsearch [get_interfaces] $ifc] >= 0} {
    remove_interface $ifc
  }
}

add_instance hdmi_pll altera_iopll
set_instance_parameter_value hdmi_pll gui_reference_clock_frequency 50.0
set_instance_parameter_value hdmi_pll gui_use_locked false
set_instance_parameter_value hdmi_pll gui_number_of_clocks 2
set_instance_parameter_value hdmi_pll gui_output_clock_frequency0 25.2
set_instance_parameter_value hdmi_pll gui_output_clock_frequency1 25.2
set_instance_parameter_value hdmi_pll gui_ps_units1 degrees
set_instance_parameter_value hdmi_pll gui_phase_shift_deg1 180.0
add_interface hdmi_refclk clock end
set_interface_property hdmi_refclk EXPORT_OF hdmi_pll.refclk
add_interface hdmi_pll_reset reset end
set_interface_property hdmi_pll_reset EXPORT_OF hdmi_pll.reset
add_interface hdmi_tx_clk clock start
set_interface_property hdmi_tx_clk EXPORT_OF hdmi_pll.outclk1

add_instance cam_0 cam_nn
add_connection clk_100.out_clk cam_0.clock
add_connection rst_in.out_reset cam_0.reset
add_connection hdmi_pll.outclk0 cam_0.video_clock
add_connection subsys_hps.lwhps2fpga cam_0.s0
set_connection_parameter_value subsys_hps.lwhps2fpga/cam_0.s0 baseAddress 0x01010000
add_connection cam_0.m0 nn_core_0.s0
set_connection_parameter_value cam_0.m0/nn_core_0.s0 baseAddress 0x0000
add_interface cam_d5m conduit end
set_interface_property cam_d5m EXPORT_OF cam_0.d5m
add_interface cam_hdmi conduit end
set_interface_property cam_hdmi EXPORT_OF cam_0.hdmi

save_system qsys_top.qsys
