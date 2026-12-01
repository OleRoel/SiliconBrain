#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Self tests for the nnfpga CLI. Usage: run_tests.sh <path-to-binary>
# Works with the mock build on a PC and with the real binary on the board.
BIN=${1:-./build/nnfpga-mock}
DIR=$(dirname "$0")
fail=0

expect() { # expect <description> <expected substring> <args...>
    desc=$1; want=$2; shift 2
    out=$("$BIN" "$@" 2>&1)
    case $out in
        *"$want"*) echo "PASS  $desc" ;;
        *) echo "FAIL  $desc"; echo "      wanted: $want"; echo "      got:    $out"; fail=1 ;;
    esac
}

expect "info id"           "0x4e4e0100"           info
expect "pass"              "result = -7.125000"   pass -7.125
expect "add"               "result = 3.750000"    add 1.5 2.25
expect "mul"               "result = -7.000000"   mul -3.5 2
expect "mul saturates"     "result = 32767.999985" mul 20000 20000
expect "neuron"            "neuron = 1.750000"    neuron none 0.5 1,-2,0.5,3 0.25,1.5,-4,2
expect "neuron relu"       "neuron = 0.000000"    neuron relu -5 1,-2,0.5,3 0.25,1.5,-4,2
expect "neuron cycles"     "fpga_cycles=6"        -v neuron none 0 1,2,3,4 1,1,1,1
expect "xor 0,0"           "y[0  ]       0.000000" forward "$DIR/../models/xor.txt" 0,0
expect "xor 0,1"           "y[0  ]       1.000000" forward "$DIR/../models/xor.txt" 0,1
expect "xor 1,0"           "y[0  ]       1.000000" forward "$DIR/../models/xor.txt" 1,0
expect "xor 1,1"           "y[0  ]       0.000000" forward "$DIR/../models/xor.txt" 1,1
expect "vector mismatch"   "x has 2 values but w has 3" neuron none 0 1,2 1,2,3
expect "bad number"        "invalid number"       add 1 foo
expect "wrong input count" "model expects 2 inputs" forward "$DIR/../models/xor.txt" 1,2,3

[ $fail -eq 0 ] && echo "All tests passed." || echo "Some tests FAILED."
exit $fail
