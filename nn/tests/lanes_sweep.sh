#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Regenerate the core for several lane counts and run the Clash simulation
# for each (no retraining). Restores the given final lane count at the end.
# Usage (from the repository root): nn/tests/lanes_sweep.sh "1 7 64" 16 [vectors]
set -e
LANES=${1:-"1 7 16 64"}
FINAL=${2:-16}
VECTORS=${3:-6}
for n in $LANES; do
    (cd nn && cabal run -v0 nn-train -- generate --lanes "$n" | tail -1)
    make -s sim SIM_VECTORS="$VECTORS" | grep -E "FAIL|/=|bit-exact"
done
(cd nn && cabal run -v0 nn-train -- generate --lanes "$FINAL" | tail -1)
