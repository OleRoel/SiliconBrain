#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Tests nncore against a generated network (network.qnet + golden.txt).
# Usage: run_nncore_tests.sh <nncore-binary> [generated-dir] [mnist_test.csv]
# With the mock binary the network comes from <generated-dir>/network.qnet;
# on the board the FPGA image must contain the same network.
BIN=${1:-./build/nncore-mock}
GEN=${2:-$(dirname "$0")/../../nn/generated}
CSV=${3:-$(dirname "$0")/../../data/mnist_test.csv}
export NNCORE_QNET="$GEN/network.qnet"
fail=0

check_not() { # check_not <description> <substring that must not appear> <command...>
    desc=$1; bad=$2; shift 2
    out=$("$@" 2>&1)
    case $out in
        *"$bad"*) echo "FAIL  $desc"; echo "      unwanted: $bad"; echo "$out" | sed 's/^/      /' | head -20; fail=1 ;;
        *) echo "PASS  $desc" ;;
    esac
}

check() { # check <description> <expected substring> <command...>
    desc=$1; want=$2; shift 2
    out=$("$@" 2>&1)
    case $out in
        *"$want"*) echo "PASS  $desc" ;;
        *) echo "FAIL  $desc"; echo "      wanted: $want"; echo "$out" | sed 's/^/      /' | head -20; fail=1 ;;
    esac
}

check "info"            "network  : hash"   "$BIN" info
check "selftest"        "vectors bit-exact" "$BIN" selftest "$GEN/golden.txt"
"$BIN" selftest "$GEN/golden.txt" >/dev/null 2>&1 || { echo "FAIL  selftest exit status"; fail=1; }

n_in=$(sed -n 's/^inputs //p' "$GEN/golden.txt")
zeros=$(awk -v n="$n_in" 'BEGIN { for (i = 0; i < n; i++) printf "0 "; }')
check "run (args)"      "argmax="           "$BIN" run $zeros
check "run (stdin)"     "argmax="           sh -c "echo '$zeros' | '$BIN' run"
check "wrong length"    "expects $n_in inputs" "$BIN" run 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

if [ "$n_in" = 784 ] && [ -f "$CSV" ]; then
    check "mnist accuracy" "accuracy 9"     "$BIN" mnist "$CSV" -n 1000
    check "mnist pipelined bit-exact" "1000/1000 images" "$BIN" mnist "$CSV" -n 1000 -q "$GEN/network.qnet"
    check "mnist serial bit-exact"    "1000/1000 images" "$BIN" mnist "$CSV" -n 1000 -q "$GEN/network.qnet" --serial
fi

# Camera block (the mock models cam_0 at 0x21010000, see hal_mock_core.c)
if [ "$n_in" = 784 ]; then
    check "info (camera)"   "feed off"          "$BIN" info
    check "cam status"      "camera   : CAM1"   "$BIN" cam status
    check "cam exposure"    "exposure 300 rows" "$BIN" cam exposure 300
    check "cam status timing" "480 rows = 20.9 ms (43.4 us per row, rows binned 2x, skipped 4x), gain 0x0d; sensor frame 506 rows = 45.5 fps at 50.0 MHz (XCLKIN 25.0)" "$BIN" cam status
    check "cam status timing at 120 MHz" "sensor frame 506 rows = 45.5 fps at 50.0 MHz (XCLKIN 20.0)" env NNCORE_CLK_HZ=120000000 "$BIN" cam status
    check "cam reg"         "= 0x1801"          "$BIN" cam reg 0
    check "cam levels"      "levels manual: black 100, white 3000" "$BIN" cam levels 100 3000
    check "cam watch"       "frame 2: digit"    "$BIN" cam watch -n 2
    check "cam watch off"   "feed off"          "$BIN" cam watch -n 1 --no-image
    check "cam start"       "feed on: the camera classifies" "$BIN" cam start
    check "cam stop"        "feed off"          "$BIN" cam stop
    check "cam preview raw" "linear (raw sensor levels" "$BIN" cam preview raw
    check "cam center on"   "centring on: the digit's centre of mass" "$BIN" cam center on
    check "cam status centring" "centring : " "$BIN" cam status
    check "cam threshold"   "threshold 100: stretched values below 100" "$BIN" cam threshold 100
    check "cam threshold off" "threshold off" "$BIN" cam threshold off
    check "cam threshold bad" "usage: nncore cam threshold" "$BIN" cam threshold 300
    check "cam status threshold" "threshold: off" "$BIN" cam status
    check "cam scale on"    "scaling on: the digit's bounding box" "$BIN" cam scale on
    check "cam scale bad"   "usage: nncore cam scale" "$BIN" cam scale maybe
    check "cam status scaling" "scaling  : off" "$BIN" cam status
    check "cam hdmi status" "monitor connected" "$BIN" cam hdmi
    check "cam hdmi rate"   "640 x 480 at 6"    "$BIN" cam hdmi
    check "cam hdmi reg"    "reg 0xf5 = 0x75"   "$BIN" cam hdmi reg 0xF5
    check "cam hdmi reinit" "(2 setups)"        "$BIN" cam hdmi reinit
    check "cam status hdmi" "hdmi     : ADV7513 found" "$BIN" cam status
    check "cam mindigit"    "a bounding box under 8 pixels (of 28), a frame contrast under 1024" "$BIN" cam mindigit 8
    check "cam mindigit contrast" "a frame contrast under 2048" "$BIN" cam mindigit 6 2048
    check "cam mindigit 0"  "min digit: no ink is no digit" "$BIN" cam mindigit 0 0
    check "cam mindigit bad" "usage: nncore cam mindigit" "$BIN" cam mindigit 40
    # exposure: a scene 30 % too bright saturates at 480 rows; autoexposure brings the brightest block to ~3700
    check "cam autoexposure" "autoexposure: brightest block 3" env NNCORE_CAM_BRIGHT=1.3 "$BIN" cam autoexposure
    check "cam autoexposure rows" "exposure 342 rows" env NNCORE_CAM_BRIGHT=1.3 "$BIN" cam autoexposure
    check "cam autoexposure bad" "usage: nncore cam autoexposure" "$BIN" cam autoexposure 5000
    check "cam margin"      "margin 3.00: a best score less than 3.00 ahead" "$BIN" cam margin 3
    check "cam margin off"  "margin off: every result is sure" "$BIN" cam margin off
    check "cam margin bad"  "usage: nncore cam margin" "$BIN" cam margin -1
    check "cam status margin" "margin   : 2.50" "$BIN" cam status
    check "cam status mindigit" "min digit: box 6 pixels, contrast 1024 of 4095" "$BIN" cam status
    # "No digit": an empty scene and a speck of 3x2 pixels (box below 6) are flagged,
    # a digit is not; the frame is classified either way
    tmp=${TMPDIR:-/tmp}/nncore-tests.$$
    mkdir -p "$tmp"
    # Whole frame from the preview buffer: the mock's "7", ink (4000 - 15 * 255) / 4 = 43, paper 1000
    check "cam grab"        "grab: 320x240 frame (2x2 quads of 640x480, 10 bit) to $tmp/grab.pgm, values 43 .. 1000" "$BIN" cam grab "$tmp/grab.pgm"
    check "cam grab file"   "P5 320 240 1023 153616" sh -c "head -c 16 '$tmp/grab.pgm' | tr '\\n' ' '; wc -c < '$tmp/grab.pgm'"
    check "cam grab bad"    "usage: nncore cam grab" "$BIN" cam grab
    check "cam search"      "search off, margin 1.50" "$BIN" cam search
    check "cam search none" "no search finished yet" "$BIN" cam search
    check "cam search margin" "search off, margin 2.50" "$BIN" cam search margin 2.5
    check "cam search on 10" "the search needs 784 -> 11" "$BIN" cam search on
    check "cam search bad"  "usage: nncore cam search" "$BIN" cam search foo
    awk 'BEGIN { printf "0"; for (i = 0; i < 784; i++) printf ",0"; printf "\n" }' > "$tmp/blank.csv"
    awk 'BEGIN { printf "0"; for (i = 0; i < 784; i++) printf ",%d", ((i == 404 || i == 405 || i == 406 || i == 432 || i == 433 || i == 434) ? 255 : 0); printf "\n" }' > "$tmp/speck.csv"
    check "cam watch blank = no digit" "no-digit" env NNCORE_CAM_CSV="$tmp/blank.csv" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
    check "cam watch speck = no digit" "no-digit" env NNCORE_CAM_CSV="$tmp/speck.csv" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
    # a faint 16x16 square: large box, but the frame's contrast is below 1024 of 4095
    awk 'BEGIN { printf "0"; for (i = 0; i < 784; i++) printf ",%d", ((i % 28 >= 6 && i % 28 < 22 && int(i / 28) >= 6 && int(i / 28) < 22) ? 40 : 0); printf "\n" }' > "$tmp/faint.csv"
    # Flat field: the mock's vignetted camera (corners at 50 %) calibrated on a white page
    check "cam flatfield status" "flat     : off, gains 1.000 .. 1.000" "$BIN" cam flatfield
    check "cam flatfield calibrate" "flat     : on, gains 1.000 .. 1.999" env NNCORE_CAM_VIGNETTE=1 NNCORE_CAM_CSV="$tmp/blank.csv" "$BIN" cam flatfield calibrate "$tmp/gains.txt"
    check "cam flatfield saved" "saved to" env NNCORE_CAM_VIGNETTE=1 NNCORE_CAM_CSV="$tmp/blank.csv" "$BIN" cam flatfield calibrate "$tmp/gains.txt"
    check "cam flatfield show" "  1.67  1.41  1.29  1.25" env NNCORE_CAM_GAINS="$tmp/gains.txt" "$BIN" cam flatfield show
    check "cam flatfield load" "flat field loaded" "$BIN" cam flatfield load "$tmp/gains.txt"
    check "cam flatfield load bad" "gains, expected 784" "$BIN" cam flatfield load "$tmp/blank.csv"
    check "cam status flat" "flat     : on (block sums corrected" env NNCORE_CAM_CTRL=0x20 "$BIN" cam status
    # the vignetted empty page is a frame-filling "digit"; corrected it has no contrast: no digit
    check_not "cam watch vignette, flat off" "no-digit" env NNCORE_CAM_VIGNETTE=1 NNCORE_CAM_CSV="$tmp/blank.csv" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
    check "cam watch vignette, flat on" "no-digit" env NNCORE_CAM_VIGNETTE=1 NNCORE_CAM_GAINS="$tmp/gains.txt" NNCORE_CAM_CSV="$tmp/blank.csv" NNCORE_CAM_CTRL=0x38 "$BIN" cam watch -n 1 --no-image
    check "cam watch faint = no digit" "no-digit" env NNCORE_CAM_CSV="$tmp/faint.csv" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
    if [ -f "$CSV" ]; then
        # A camera frame of MNIST row 1 must give the same digit as 'nncore mnist'.
        row1=$("$BIN" -v mnist "$CSV" -n 1 | sed -n 's/^#1 label=[0-9]* predicted=\([0-9]*\).*/\1/p')
        check "cam watch = mnist row 1" "frame 1: digit $row1 " env NNCORE_CAM_CSV="$CSV" "$BIN" cam watch -n 1 --no-image
        # MNIST digits are already size-normalised: scaling keeps the digit
        check "cam watch --soft-scale" "frame 1: digit $row1 " env NNCORE_CAM_CSV="$CSV" "$BIN" cam watch -n 1 --soft-scale --qnet "$GEN/network.qnet"
        # The same in the (mock) fabric: SCALE + CENTER, same digit, box reported
        check "cam watch --pixels" "pixels: 0 0 0" env NNCORE_CAM_CSV="$CSV" "$BIN" cam watch -n 1 --no-image --pixels
        check "cam watch scale" "frame 1: digit $row1 " env NNCORE_CAM_CSV="$CSV" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
        check "cam watch scale box" "  box " env NNCORE_CAM_CSV="$CSV" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 1 --no-image
        check "cam status scale" "scaling  : on (box to 20 pixels" env NNCORE_CAM_CTRL=0x10 "$BIN" cam status
        # two MNIST digits (rows 1 and 2) at half width side by side: MULTI reads two digits
        awk -F, 'NR == 1 || NR == 2 { for (i = 0; i < 784; i++) p[NR, i] = $(i + 2) }
                 NR == 2 { printf "0"
                           for (y = 0; y < 28; y++) for (x = 0; x < 28; x++) {
                               v = 0
                               if (y >= 7 && y < 21) { r = NR - (x < 14); xx = 2 * (x % 14); v = p[x < 14 ? 1 : 2, 2 * (y - 7) * 28 + xx] }
                               printf ",%d", v }
                           printf "\n"; exit }' "$CSV" > "$tmp/two.csv"
        check "cam multi on"    "multi on: digits side by side" "$BIN" cam multi on
        check "cam watch multi two" "digits [0-9?][0-9?]" sh -c "NNCORE_CAM_CSV='$tmp/two.csv' NNCORE_CAM_CTRL=0x58 '$BIN' cam watch -n 1 --no-image | grep -o 'digits [0-9?]*' | sed 's/^digits \(..\)$/digits [0-9?][0-9?]/'"
        check "cam watch multi one" "digits $row1" env NNCORE_CAM_CSV="$CSV" NNCORE_CAM_CTRL=0x58 "$BIN" cam watch -n 1 --no-image
        check "cam status multi" "multi    : on" env NNCORE_CAM_CTRL=0x58 "$BIN" cam status
        check_not "cam watch digit is a digit" "no-digit" env NNCORE_CAM_CSV="$CSV" NNCORE_CAM_CTRL=0x18 "$BIN" cam watch -n 3 --no-image
    fi
fi

rm -rf "${tmp:-/nonexistent}"
[ $fail -eq 0 ] && echo "All nncore tests passed." || echo "Some nncore tests FAILED."
exit $fail
