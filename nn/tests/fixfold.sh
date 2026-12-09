#!/bin/bash
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Runs the fixfold generator this project uses, with the arguments given (paths absolute: it
# runs in another directory):
#
#  - FIXFOLD=DIR: a checkout of fixfold (cabal run in DIR; it measures with DIR's clash/);
#  - else the fixfold from Hackage that nn/'s plan has: a build tool of exe:clash in
#    nn/silicon-brain.cabal, which pins its versions (and fixfold-blocks').
#
# `fixfold.sh --describe` prints the version in use instead (for fixfold.version): git describe
# of the checkout, or fixfold-X.Y.Z (Hackage).
#
# `fixfold.sh --get-blocks DIR` (from Hackage only): the source of the fixfold-blocks version in
# nn/'s plan into DIR (DIR/src, DIR/.version), unless DIR has it already. The VHDL build and the
# simulation compile the blocks from source (-iDIR/src), as from a checkout's clash/src: Clash
# builds hardware from the code it compiles itself, and the installed package does not give the
# same VHDL.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FIXFOLD=${FIXFOLD-}

if [ -n "$FIXFOLD" ]; then
    test -d "$FIXFOLD/clash/src" || { echo "fixfold not found at $FIXFOLD (FIXFOLD)" >&2; exit 1; }
    if [ "${1-}" = --describe ]; then
        git -C "$FIXFOLD" describe --always --dirty 2>/dev/null || echo "(no git) at $FIXFOLD"
        exit 0
    fi
    cd "$FIXFOLD"
    exec cabal run -v0 fixfold -- "$@"
fi

cd "$ROOT/nn"
# builds fixfold and fixfold-blocks too (exe:clash's build tool and dependency)
cabal build -v0 exe:clash
if [ "${1-}" = --get-blocks ]; then
    dir=$(realpath -m "$OLDPWD/${2:?--get-blocks DIR}")
    ver=$(grep -o '"pkg-name":"fixfold-blocks","pkg-version":"[^"]*"' dist-newstyle/cache/plan.json \
          | sed 's/.*"pkg-version":"//; s/"$//' | head -1)
    [ -n "$ver" ] || { echo "fixfold-blocks not in nn/'s plan (build-depends of exe:clash)" >&2; exit 1; }
    if [ "$(cat "$dir/.version" 2>/dev/null)" != "fixfold-blocks-$ver" ]; then
        rm -rf "$dir" "$dir.tmp"
        mkdir -p "$dir.tmp"
        cabal get -v0 "fixfold-blocks-$ver" -d "$dir.tmp"
        mv "$dir.tmp/fixfold-blocks-$ver" "$dir"
        rmdir "$dir.tmp"
        echo "fixfold-blocks-$ver" > "$dir/.version"
    fi
    exit 0
fi
bin=$(cabal exec -v0 -- sh -c 'command -v fixfold') \
    || { echo "fixfold not in nn/'s plan (build-tool-depends of exe:clash)" >&2; exit 1; }
if [ "${1-}" = --describe ]; then
    # the store directory is fixfold-X.Y.Z-e-fixfold-<hash>
    echo "$(basename "$(dirname "$(dirname "$bin")")" | sed 's/-e-fixfold-.*//') (Hackage)"
    exit 0
fi
exec "$bin" "$@"
