#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Write the nn_core image to the DE25-Nano's QSPI flash so it is loaded at
# every power-on (instead of Terasic's original GHRD). Same conversion as
# Terasic's sof_to_jic.bat. Keep Terasic's golden_top_hps.jic to go back.
#
# Usage: quartus/flash.sh [sof]
# Env:   CABLE=<n>          (default 1)
#        FLASH_LOADER=<opn> (default A5EB013BB23BCS)
#
# The DE25-Nano's silicon reports JTAG IDCODE 0x4362C0DD, which jtagconfig
# lists as A5EB013BB23BCS. Terasic's sof_to_jic.bat uses A5EB013BB23B, whose
# helper image expects 0xC362C0DD and fails with "device chain does not match".
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SOF=${1:-$ROOT/build/ghrd/output_files/golden_top_hps.sof}
JIC=${SOF%.sof}.jic
CABLE=${CABLE:-1}
FLASH_LOADER=${FLASH_LOADER:-A5EB013BB23BCS}
[ -f "$SOF" ] || { echo "$SOF not found - run 'make bitstream' first" >&2; exit 1; }

quartus_pfg -c "$SOF" "$JIC" -o device=MT25QU128 -o flash_loader="$FLASH_LOADER" -o mode=ASX4
jtagconfig
quartus_pgm -c "$CABLE" -m jtag -o "pvi;$JIC"
echo "QSPI programmed. Power-cycle the board (MSEL must be AS mode)."
