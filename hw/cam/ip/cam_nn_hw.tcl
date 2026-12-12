# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Platform Designer component for the TRDB-D5M camera pipeline
# (hw/cam/rtl/cam_nn.vhd): 28x28 gray images from the camera straight into
# the Clash-generated nn_core, plus the HDMI preview. quartus/build_ghrd.sh
# copies this directory to build/ghrd/ip/cam_nn/ip/ (the RTL to ../rtl/) and
# connects the instance with quartus/add_cam.tcl:
#   subsys_hps.lwhps2fpga -> cam_0.s0      (0x0101_0000 = HPS 0x2101_0000)
#   cam_0.m0              -> nn_core_0.s0  (0x0000, arbitrated with the HPS)
#   hdmi_pll.outclk0      -> cam_0.video_clock (25.2 MHz)
#   cam_0.d5m / cam_0.hdmi -> exported as cam_d5m / cam_hdmi, wired to GPIO1
#                            and the ADV7513 in golden_top.v
# The PIXCLK domain lives inside the component (conduit input d5m_pixclk);
# the clock constraints are in quartus/cam_d5m.sdc and quartus/cam_hdmi.sdc.
package require -exact qsys 24.1

set_module_property NAME          cam_nn
set_module_property DISPLAY_NAME  "TRDB-D5M camera to nn_core"
set_module_property DESCRIPTION   "640x480 Bayer -> 28x28 gray -> nn_core inputs (Avalon-MM master), status/image slave"
set_module_property VERSION       1.0
set_module_property GROUP         Custom
set_module_property EDITABLE      false

add_fileset synth QUARTUS_SYNTH "" ""
set_fileset_property synth TOP_LEVEL cam_nn
add_fileset_file i2c_byte_engine.vhd VHDL PATH ../rtl/i2c_byte_engine.vhd
add_fileset_file d5m_i2c_config.vhd  VHDL PATH ../rtl/d5m_i2c_config.vhd
add_fileset_file d5m_frame_stats.vhd VHDL PATH ../rtl/d5m_frame_stats.vhd
add_fileset_file d5m_gray28.vhd      VHDL PATH ../rtl/d5m_gray28.vhd
add_fileset_file cam_nn_feeder.vhd   VHDL PATH ../rtl/cam_nn_feeder.vhd
add_fileset_file hdmi_layout_pkg.vhd VHDL PATH ../rtl/hdmi_layout_pkg.vhd
add_fileset_file d5m_preview_buf.vhd VHDL PATH ../rtl/d5m_preview_buf.vhd
add_fileset_file hdmi_preview.vhd    VHDL PATH ../rtl/hdmi_preview.vhd
add_fileset_file adv7513_config.vhd  VHDL PATH ../rtl/adv7513_config.vhd
add_fileset_file cam_search_pkg.vhd  VHDL PATH ../rtl/cam_search_pkg.vhd
add_fileset_file d5m_levels.vhd      VHDL PATH ../rtl/d5m_levels.vhd
add_fileset_file cam_search.vhd      VHDL PATH ../rtl/cam_search.vhd
add_fileset_file cam_nn.vhd          VHDL PATH ../rtl/cam_nn.vhd TOP_LEVEL_FILE

# --- clock / reset (same 100 MHz as nn_core and the LWH2F bridge) -------------
add_interface clock clock end
set_interface_property clock clockRate 100000000
add_interface_port clock clk clk Input 1

add_interface reset reset end
set_interface_property reset associatedClock clock
set_interface_property reset synchronousEdges BOTH
add_interface_port reset reset reset Input 1

# --- s0: control/status + image copy for the HPS (2 KiB) -----------------------
add_interface s0 avalon end
set_interface_property s0 associatedClock clock
set_interface_property s0 associatedReset reset
set_interface_property s0 addressUnits WORDS
set_interface_property s0 readLatency 1
set_interface_property s0 readWaitTime 0
set_interface_property s0 writeWaitTime 0
set_interface_property s0 maximumPendingReadTransactions 0
set_interface_property s0 bitsPerSymbol 8
set_interface_property s0 explicitAddressSpan 2048
add_interface_port s0 avs_address   address   Input  9
add_interface_port s0 avs_read      read      Input  1
add_interface_port s0 avs_write     write     Input  1
add_interface_port s0 avs_writedata writedata Input  32
add_interface_port s0 avs_readdata  readdata  Output 32

# --- m0: writes the camera image into nn_core and starts it --------------------
add_interface m0 avalon start
set_interface_property m0 associatedClock clock
set_interface_property m0 associatedReset reset
set_interface_property m0 addressUnits SYMBOLS
set_interface_property m0 bitsPerSymbol 8
set_interface_property m0 burstOnBurstBoundariesOnly false
set_interface_property m0 doStreamReads false
set_interface_property m0 doStreamWrites false
set_interface_property m0 linewrapBursts false
set_interface_property m0 maximumPendingReadTransactions 1
set_interface_property m0 readLatency 0
add_interface_port m0 avm_address       address       Output 14
add_interface_port m0 avm_read          read          Output 1
add_interface_port m0 avm_write         write         Output 1
add_interface_port m0 avm_writedata     writedata     Output 32
add_interface_port m0 avm_readdata      readdata      Input  32
add_interface_port m0 avm_waitrequest   waitrequest   Input  1
add_interface_port m0 avm_readdatavalid readdatavalid Input  1

# --- d5m: camera header pins (GPIO1) --------------------------------------------
add_interface d5m conduit end
set_interface_property d5m associatedClock ""
set_interface_property d5m associatedReset ""
add_interface_port d5m d5m_pixclk  pixclk  Input  1
add_interface_port d5m d5m_d       d       Input  12
add_interface_port d5m d5m_fval    fval    Input  1
add_interface_port d5m d5m_lval    lval    Input  1
add_interface_port d5m d5m_xclkin  xclkin  Output 1
add_interface_port d5m d5m_reset_n reset_n Output 1
add_interface_port d5m d5m_trigger trigger Output 1
add_interface_port d5m d5m_sclk    sclk    Output 1
add_interface_port d5m d5m_sdata   sdata   Bidir  1

# --- video_clock: 25.2 MHz pixel clock of the HDMI preview (hdmi_pll) ----------
add_interface video_clock clock end
set_interface_property video_clock clockRate 0
add_interface_port video_clock vclk clk Input 1

# --- hdmi: ADV7513 transmitter (video data, syncs, I2C, interrupt) --------------
add_interface hdmi conduit end
set_interface_property hdmi associatedClock ""
set_interface_property hdmi associatedReset ""
add_interface_port hdmi hdmi_d     d     Output 24
add_interface_port hdmi hdmi_de    de    Output 1
add_interface_port hdmi hdmi_hs    hs    Output 1
add_interface_port hdmi hdmi_vs    vs    Output 1
add_interface_port hdmi hdmi_scl   scl   Output 1
add_interface_port hdmi hdmi_sda   sda   Bidir  1
add_interface_port hdmi hdmi_int_n int_n Input  1
