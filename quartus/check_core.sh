#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Standalone synthesis + fit + timing of the Clash-generated nn_core on the
# DE25-Nano device (no HPS, virtual pins). Quick feedback on resources and
# 100 MHz timing without a full GHRD build.
#
# Usage: quartus/check_core.sh [vhdl-dir] [work-dir]
set -eu
VHDL_DIR=$(realpath "${1:-build/vhdl/NNCore.topEntity}")
WORK=${2:-build/core_check}
mkdir -p "$WORK"
cd "$WORK"

{
  echo 'set_global_assignment -name FAMILY "Agilex 5"'
  echo 'set_global_assignment -name DEVICE A5EB013BB23BE4SCS'
  echo 'set_global_assignment -name TOP_LEVEL_ENTITY nn_core'
  echo 'set_global_assignment -name VHDL_INPUT_VERSION VHDL_2008'
  echo 'set_global_assignment -name SDC_FILE core.sdc'
  echo 'set_instance_assignment -name VIRTUAL_PIN ON -to *'
  for f in "$VHDL_DIR"/*_types.vhdl; do echo "set_global_assignment -name VHDL_FILE $f"; done
  for f in "$VHDL_DIR"/*.vhdl; do
    case "$f" in *_types.vhdl) ;; *) echo "set_global_assignment -name VHDL_FILE $f" ;; esac
  done
} > nn_core_check.qsf
echo 'PROJECT_REVISION = "nn_core_check"' > nn_core_check.qpf
cat > core.sdc <<'EOF'
create_clock -name clk -period 10.000 [get_ports clk]
derive_clock_uncertainty
EOF

quartus_syn nn_core_check | grep -E "^Error|successful|unsuccessful"
quartus_fit nn_core_check | grep -E "^Error|successful|unsuccessful"
quartus_sta nn_core_check | grep -E "^Error|Worst-case (setup|hold) slack|successful"
grep -E "Logic utilization|M20K|DSP Blocks|Total RAM Blocks|Total block memory" output_files/nn_core_check.fit.summary 2>/dev/null || \
  grep -E "Logic utilization|M20K|DSP|block memory" nn_core_check.fit.summary 2>/dev/null || true
