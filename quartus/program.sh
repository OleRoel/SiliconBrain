#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Program the DE25-Nano over JTAG (on-board USB-Blaster) with the image that
# contains the HPS first-stage boot loader. The FPGA is reconfigured and the
# HPS reboots: it loads U-Boot and Linux from the SD card again.
#
# Usage: quartus/program.sh [sof]     Env: CABLE=<n> (default 1, see jtagconfig)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SOF=${1:-$ROOT/build/ghrd/output_files/golden_top_hps.sof}
CABLE=${CABLE:-1}
[ -f "$SOF" ] || { echo "$SOF not found - run 'make bitstream' first" >&2; exit 1; }
jtagconfig
quartus_pgm -c "$CABLE" -m jtag -o "p;$SOF"
echo "Programmed. Wait for Linux to boot, then run 'make deploy'."
