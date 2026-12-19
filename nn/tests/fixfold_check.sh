#!/bin/bash
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Checks the fixfold this project uses (nn/tests/fixfold.sh: from Hackage, or a checkout at
# FIXFOLD) against this project's own references, for the stream core (CORE=stream). Run from
# the repository root (`make fixfold-check`); writes only to build/fixfold-check.
#
# fixfold's formats (arithmetic, network hash, golden files, the nn_core register map) are
# specified in its docs/formats.md; this script checks that the version in use still meets them
# for the adopted network:
#
#  1. Generate the stream core of ONNX with STREAM_ARGS, as `make stream` does (with --qnet).
#  2. Network hash and CYCLES as adopted (ADOPTED_HASH, ADOPTED_CYCLES; skipped if empty).
#  3. The C mock core (sw/build/nncore-mock: qnet.h, this project's own integer arithmetic)
#     computes every vector of the generated golden.txt bit-exact (outputs and argmax; it
#     does not model the stream core's CYCLES, which step 2 checks).
#  4. If nn/generated-stream exists (the core built for the board): ROM files, golden.txt and
#     network.qnet are identical but for comment lines, so the version in use builds the same core.
set -eu
FIXFOLD=${FIXFOLD-}
export FIXFOLD
ONNX=${ONNX:-nn/cnn/network.onnx}
STREAM_ARGS=${STREAM_ARGS-}
STREAM_GOLDEN=${STREAM_GOLDEN:-nn/generated/golden.txt}
ADOPTED_HASH=${ADOPTED_HASH-}
ADOPTED_CYCLES=${ADOPTED_CYCLES-}
OUT=build/fixfold-check
fail=0

echo "fixfold $(nn/tests/fixfold.sh --describe)${FIXFOLD:+ at $FIXFOLD}"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== 1. generate $ONNX $STREAM_ARGS"
# shellcheck disable=SC2086  # STREAM_ARGS is a list of arguments
nn/tests/fixfold.sh generate "$(realpath "$ONNX")" \
    --out "$(realpath "$OUT")" --top nncore --qnet \
    --golden "$(realpath "$STREAM_GOLDEN")" $STREAM_ARGS > "$OUT/generate.log" 2>&1 \
  || { tail -20 "$OUT/generate.log"; echo "FAIL: fixfold generate"; exit 1; }
grep -E '^Q[0-9]' "$OUT/generate.log" | sed 's/^/  /'

echo "== 2. hash and CYCLES as adopted"
hash=$(awk '$1 == "hash" {print $2}' "$OUT/golden.txt")
cycles=$(awk '$1 == "cycles" {print $2}' "$OUT/golden.txt")
if [ -n "$ADOPTED_HASH" ]; then
    if [ "$hash" = "$ADOPTED_HASH" ]; then echo "  hash $hash: as adopted"
    else echo "  FAIL: hash $hash, adopted $ADOPTED_HASH"; fail=1; fi
else echo "  hash $hash (no ADOPTED_HASH for this network, not compared)"; fi
if [ -n "$ADOPTED_CYCLES" ]; then
    if [ "$cycles" = "$ADOPTED_CYCLES" ]; then echo "  CYCLES $cycles: as adopted"
    else echo "  FAIL: CYCLES $cycles, adopted $ADOPTED_CYCLES"; fail=1; fi
else echo "  CYCLES $cycles (no ADOPTED_CYCLES for this network, not compared)"; fi

echo "== 3. C mock core (qnet.h) on the generated golden.txt"
make -s -C sw mock >/dev/null
# the mock reports 0 cycles for a CNN: compare outputs and argmax only
sed 's/^cycles .*/cycles 0/' "$OUT/golden.txt" > "$OUT/golden_mock.txt"
if NNCORE_QNET="$OUT/network.qnet" sw/build/nncore-mock selftest "$OUT/golden_mock.txt" > "$OUT/mock.log" 2>&1; then
    tail -1 "$OUT/mock.log" | sed 's/^/  /'
else
    tail -5 "$OUT/mock.log" | sed 's/^/  /'; echo "  FAIL: C mock core"; fail=1
fi

echo "== 4. same core as nn/generated-stream"
if [ -d nn/generated-stream ]; then
    for f in $(cd "$OUT" && ls -- *.weights *.biases golden.txt network.qnet); do
        # comment lines (# ...) name the generator and may change with its version
        if cmp -s <(grep -v '^#' "$OUT/$f") <(grep -v '^#' "nn/generated-stream/$f"); then
            echo "  $f: identical (comment lines not compared)"
        else echo "  FAIL: $f differs from nn/generated-stream/$f"; fail=1; fi
    done
else
    echo "  nn/generated-stream not built (make stream): skipped"
fi

if [ $fail = 0 ]; then echo "fixfold-check: PASS"; else echo "fixfold-check: FAIL"; exit 1; fi
