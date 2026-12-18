#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Simulate the TRDB-D5M camera blocks with Questa FSE or GHDL:
#   cam_test_tb  I2C config + host requests + frame statistics (bring-up design)
#   cam_nn_tb    camera pipeline + the real Clash nn_core, bit-exact against
#                nn/generated/golden.txt: 2x2 blocks on 64x60 frames (all
#                checks), then the real 640x480 geometry with 16x16 blocks
#   cam_hdmi_tb  HDMI preview: ADV7513 setup, video timing and two whole
#                screens pixel by pixel (writes hdmi_frame.ppm)
# cam_nn_tb and cam_hdmi_tb need the Clash VHDL ('make vhdl'). The
# synthesisable camera RTL is compiled as VHDL-93, the language version the
# GHRD project uses.
# Usage: hw/cam/sim/run_sim.sh [quick]   (quick: skip the 640x480 runs)
# Env:   SIM=questa|ghdl  simulator (default: Questa if vsim is in PATH, else GHDL)
set -eu
cd "$(dirname "$0")"
MODE=${1:-full}
if [ -z "${SIM:-}" ]; then
    if command -v vsim >/dev/null 2>&1; then SIM=questa; else SIM=ghdl; fi
fi
NN=../../../build/vhdl/NNCore.topEntity
RTL="../rtl/i2c_byte_engine.vhd ../rtl/d5m_i2c_config.vhd ../rtl/d5m_frame_stats.vhd
     ../rtl/d5m_gray28.vhd ../rtl/cam_nn_feeder.vhd ../rtl/hdmi_layout_pkg.vhd
     ../rtl/d5m_preview_buf.vhd ../rtl/hdmi_preview.vhd ../rtl/adv7513_config.vhd
     ../rtl/cam_search_pkg.vhd ../rtl/d5m_levels.vhd ../rtl/cam_search.vhd
     ../rtl/cam_nn.vhd"
TB="../rtl/cam_test_top.vhd ../tb/mt9p001_i2c_model.vhd ../tb/adv7513_i2c_model.vhd
    ../tb/cam_test_tb.vhd"
NNSRC=""
if [ -f "$NN/nn_core.vhdl" ]; then
    # The Clash VHDL must belong to the network of golden.txt ('make cam-sim' runs 'make vhdl'
    # first; called directly, a VHDL older than nn/generated gives score mismatches)
    if [ ../../../nn/generated/NNCore.hs -nt "$NN/nn_core.vhdl" ]; then
        echo "error: $NN is older than nn/generated/NNCore.hs - run 'make vhdl' (or 'make cam-sim')" >&2
        exit 1
    fi
    NNSRC="$NN/nn_core_types.vhdl $NN/nn_core.vhdl"
    TB="$TB ../tb/cam_nn_tb.vhd ../tb/cam_hdmi_tb.vhd"
else
    echo "note: $NN/nn_core.vhdl missing ('make vhdl'), skipping cam_nn_tb and cam_hdmi_tb" >&2
fi

fail=0
CLK_HZ=${CLK_HZ:-100000000}   # system clock the testbenches run cam_nn at
# check <log>: print the result lines, fail unless PASS and no error. Metavalue
# warnings are only tolerated inside nn_core (Clash drives don't-care RAM
# addresses while a write port is idle); anywhere else they count as failures.
check() {
    grep -E "PASS|FAIL|\*\* (Error|Fatal)|failed" "$1" | sed 's/^# //' | head -20 || true
    meta=$(awk '/Warning: NUMERIC_STD/ { w = $0; getline; if ($0 !~ /\/core/) n++ } END { print n + 0 }' "$1")
    [ "$meta" -eq 0 ] || echo "FAIL: $meta numeric_std warning(s) outside nn_core, see hw/cam/sim/$1"
    if ! grep -q "PASS:" "$1" || grep -q -E "FAIL|\*\* (Error|Fatal)" "$1" || [ "$meta" -ne 0 ]; then
        fail=1
    fi
}

if [ "$SIM" = questa ] && command -v vsim >/dev/null 2>&1; then
    [ -d work ] || vlib work >/dev/null
    vcom -quiet -93 $RTL
    [ -z "$NNSRC" ] || vcom -quiet -93 $NNSRC
    vcom -quiet -2008 $TB
    sim() { # sim <log> <vsim args...>
        log=$1; shift
        vsim -c -quiet "$@" -do "run -all; quit -f" > "$log" 2>&1 || true
        check "$log"
    }
    sim cam_test_tb.log cam_test_tb
    if [ -n "$NNSRC" ]; then
        sim cam_nn_tb_b2.log cam_nn_tb -gCLK_HZ=$CLK_HZ
        if [ "$MODE" != quick ]; then
            sim cam_nn_tb_b16.log cam_nn_tb -gBLOCK_LOG2=4 -gN_IMAGES=1 -gQUICK=true -gCLK_HZ=$CLK_HZ
            sim cam_hdmi_tb.log cam_hdmi_tb -gCLK_HZ=$CLK_HZ
        fi
    fi
elif [ "$SIM" = ghdl ] && command -v ghdl >/dev/null 2>&1; then
    ghdl -a --std=08 $RTL $NNSRC $TB
    sim() { # sim <log> <top> [run options...]
        log=$1; top=$2; shift 2
        ghdl -e --std=08 "$top"
        ghdl -r --std=08 "$top" "$@" --ieee-asserts=disable > "$log" 2>&1 || true
        check "$log"
    }
    sim cam_test_tb.log cam_test_tb
    if [ -n "$NNSRC" ]; then
        sim cam_nn_tb_b2.log cam_nn_tb -gCLK_HZ=$CLK_HZ
        if [ "$MODE" != quick ]; then
            sim cam_nn_tb_b16.log cam_nn_tb -gBLOCK_LOG2=4 -gN_IMAGES=1 -gQUICK=true -gCLK_HZ=$CLK_HZ
            sim cam_hdmi_tb.log cam_hdmi_tb -gCLK_HZ=$CLK_HZ
        fi
    fi
else
    echo "Simulator '$SIM' not found in PATH (vsim for Questa, ghdl for GHDL)." >&2
    exit 1
fi
exit $fail
