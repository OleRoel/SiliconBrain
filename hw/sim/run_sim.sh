#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Kompiliert und simuliert die Testbench mit Questa (Altera FSE) oder GHDL.
# Aufruf: ./run_sim.sh   (aus hw/sim)
set -e
cd "$(dirname "$0")"
SRC="../rtl/nn_accel_pkg.vhd ../rtl/nn_accel_avmm.vhd ../tb/nn_accel_avmm_tb.vhd"

if command -v vsim >/dev/null 2>&1; then
    [ -d work ] || vlib work
    vcom -2008 $SRC
    vsim -c nn_accel_avmm_tb -do "run -all; quit -f"
elif command -v ghdl >/dev/null 2>&1; then
    ghdl -a --std=08 $SRC
    ghdl -e --std=08 nn_accel_avmm_tb
    ghdl -r --std=08 nn_accel_avmm_tb
else
    echo "Weder vsim (Questa) noch ghdl im PATH gefunden." >&2
    exit 1
fi
