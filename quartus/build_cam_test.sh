#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Build the standalone TRDB-D5M bring-up bitstream (hw/cam, no HPS) in
# build/cam_test. Usage: quartus/build_cam_test.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$ROOT/build/cam_test
mkdir -p "$WORK/ip"
cp "$ROOT/hw/cam/syn/cam_test.qsf" "$ROOT/hw/cam/syn/cam_test.sdc" "$WORK/"
# Copy the IP so that generated IP files stay out of the source tree.
cp "$ROOT/hw/cam/syn/ip/reset_release.ip" "$WORK/ip/"
echo 'PROJECT_REVISION = "cam_test"' > "$WORK/cam_test.qpf"
cd "$WORK"

# Full logs in build/cam_test/<tool>.log; only errors and summaries are printed.
run() {
    tool=$1; pattern=$2
    if ! "$tool" cam_test > "$tool.log" 2>&1; then
        grep -E "^Error" "$tool.log" | head -20
        echo "$tool failed, see $WORK/$tool.log" >&2
        exit 1
    fi
    grep -E "$pattern" "$tool.log" || true
}
if ! quartus_ipgenerate --run_default_mode_op cam_test > quartus_ipgenerate.log 2>&1; then
    grep -E "^Error" quartus_ipgenerate.log | head -20
    echo "quartus_ipgenerate failed, see $WORK/quartus_ipgenerate.log" >&2
    exit 1
fi
run quartus_syn "was successful"
run quartus_fit "was successful"
run quartus_sta "Worst-case (setup|hold) slack|was successful"
run quartus_asm "was successful"
grep -E "Logic utilization" output_files/cam_test.fit.summary || true
echo "Bitstream: $WORK/output_files/cam_test.sof"
