# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# =============================================================================
# nn_accel_avmm_hw.tcl - Platform Designer Komponentenbeschreibung
# -----------------------------------------------------------------------------
# Macht nn_accel_avmm in Platform Designer verfuegbar. Den Ordner hw/ip in
# Platform Designer unter Tools > Options > IP Search Path eintragen (oder in
# den Projektordner kopieren), dann erscheint "NN Accelerator (Avalon-MM)"
# im IP-Katalog unter "Custom".
#
# Anschluss im System:
#   lwhps2fpga (AXI Master der HPS)  ->  nn_accel_0.s0
#   Taktquelle der LWH2F-Bridge     ->  nn_accel_0.clock
#   Reset                            ->  nn_accel_0.reset
# Basisadresse 0x0000_0000 im LWH2F-Fenster => CPU-Adresse 0x2000_0000.
# =============================================================================
package require -exact qsys 24.1

set_module_property NAME          nn_accel_avmm
set_module_property DISPLAY_NAME  "NN Accelerator (Avalon-MM)"
set_module_property DESCRIPTION   "Q16.16 data processor / neuron MAC unit for the DE25 HPS"
set_module_property VERSION       1.0
set_module_property GROUP         Custom
set_module_property AUTHOR        ""
set_module_property EDITABLE      true
set_module_property INTERNAL      false

# --- Quelldateien -------------------------------------------------------------
add_fileset synth QUARTUS_SYNTH "" ""
set_fileset_property synth TOP_LEVEL nn_accel_avmm
add_fileset_file nn_accel_pkg.vhd  VHDL PATH ../../rtl/nn_accel_pkg.vhd
add_fileset_file nn_accel_avmm.vhd VHDL PATH ../../rtl/nn_accel_avmm.vhd TOP_LEVEL_FILE

add_fileset sim SIM_VHDL "" ""
set_fileset_property sim TOP_LEVEL nn_accel_avmm
add_fileset_file nn_accel_pkg.vhd  VHDL PATH ../../rtl/nn_accel_pkg.vhd
add_fileset_file nn_accel_avmm.vhd VHDL PATH ../../rtl/nn_accel_avmm.vhd

# --- Takt ---------------------------------------------------------------------
add_interface clock clock end
set_interface_property clock clockRate 0
add_interface_port clock clk clk Input 1

# --- Reset (synchron, High-aktiv) --------------------------------------------
add_interface reset reset end
set_interface_property reset associatedClock clock
set_interface_property reset synchronousEdges DEASSERT
add_interface_port reset reset reset Input 1

# --- Avalon-MM Slave ----------------------------------------------------------
add_interface s0 avalon end
set_interface_property s0 associatedClock      clock
set_interface_property s0 associatedReset      reset
set_interface_property s0 addressUnits         WORDS
set_interface_property s0 readLatency          1
set_interface_property s0 readWaitTime         0
set_interface_property s0 writeWaitTime        0
set_interface_property s0 maximumPendingReadTransactions 0
set_interface_property s0 bitsPerSymbol        8
set_interface_property s0 explicitAddressSpan  256

add_interface_port s0 avs_s0_address   address   Input  6
add_interface_port s0 avs_s0_read      read      Input  1
add_interface_port s0 avs_s0_write     write     Input  1
add_interface_port s0 avs_s0_writedata writedata Input  32
add_interface_port s0 avs_s0_readdata  readdata  Output 32
