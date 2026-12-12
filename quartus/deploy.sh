#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Copy nncore and the generated test vectors to the board and run the
# bit-exact self test there; then start the camera feed (with centring) if there is one.
#
# Usage: quartus/deploy.sh [user@board]   (default terasic@192.168.1.100: the board's fixed
#        address on the direct cable; on a LAN it also announces terasic@de25-nano.local
#        over mDNS; docs/design.md. The user needs SSH keys and passwordless sudo.)
# Env:   MNIST_CSV=<path>  MNIST test CSV to copy and measure accuracy with
#                          (default: data/mnist_test.csv, if the model has 784 inputs;
#                          MNIST_CSV= to skip)
#        CAM_FEED=0        do not turn on the camera feed + centring at the end (default 1)
#        CAM_SCALE=off     do not scale the digit to MNIST size with the feed (default on;
#                          iPad test 2026-11-23: 95.3 % vs. 87.9 % without)
#        CAM_THRESHOLD=<n> background threshold set with the feed (0..255, default 96;
#                          64 from the ring-light card test 2026-11-23 left shadow
#                          blobs in the photo set-up of 2026-12-09; 0 = off)
#        GOLDEN=<file>     golden vectors for the selftest (default nn/generated/golden.txt;
#                          make deploy CORE=stream: nn/generated-stream/golden.txt, its cycles)
#        QNET=<file>       the network for nncore's bit-exact reference (default
#                          nn/generated/network.qnet; make deploy CORE=stream:
#                          nn/generated-stream/network.qnet, written by fixfold, also CNNs)
set -eu
CAM_FEED=${CAM_FEED:-1}
CAM_THRESHOLD=${CAM_THRESHOLD:-96}
CAM_SCALE=${CAM_SCALE:-on}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BOARD=${1:-terasic@192.168.1.100}
DEST=/home/terasic/nncore
BIN=$ROOT/sw/build/nncore
GEN=$ROOT/nn/generated
GOLDEN=${GOLDEN:-$GEN/golden.txt}
QNET=${QNET:-$GEN/network.qnet}
[ -f "$BIN" ] || { echo "$BIN not found - run 'make sw' first" >&2; exit 1; }

ssh "$BOARD" "mkdir -p $DEST"
scp "$BIN" "$ROOT/quartus/board/camfeed.sh" "$BOARD:$DEST/"
scp "$QNET" "$BOARD:$DEST/network.qnet"
scp "$GOLDEN" "$BOARD:$DEST/golden.txt"
# A running camera feed (e.g. from the previous deploy) owns nn_core; the tests refuse to
# run then, so stop it first (no-op error on images without cam_0).
ssh "$BOARD" "cd $DEST && { sudo ./nncore cam search off >/dev/null 2>&1; sudo ./nncore cam stop >/dev/null 2>&1 || true; } && sudo ./nncore info && sudo ./nncore selftest golden.txt"
MNIST_CSV=${MNIST_CSV-$ROOT/data/mnist_test.csv}
if [ -n "$MNIST_CSV" ] && [ -f "$MNIST_CSV" ] && grep -q "^inputs 784$" "$GOLDEN"; then
  scp "$MNIST_CSV" "$BOARD:$DEST/mnist_test.csv"
  ssh "$BOARD" "cd $DEST && sudo ./nncore mnist mnist_test.csv -q network.qnet"
fi
# Camera block (images built with WITH_CAM=1); informational only.
if ssh "$BOARD" "cd $DEST && sudo ./nncore cam status"; then
  # FEED, CENTER, SCALE and THRESHOLD are off after every FPGA configuration: start live
  # classification (HDMI panel) with scaling, centring and the background threshold, after the tests
  # above so they do not share nn_core with it.
  if [ "$CAM_FEED" = 1 ]; then
    # the same script the board runs at boot (make autostart): threshold, centring, scaling,
    # a saved flat-field calibration (flatfield.txt on the board), then the feed
    ssh "$BOARD" "cd $DEST && sudo CAM_THRESHOLD=$CAM_THRESHOLD CAM_SCALE=$CAM_SCALE ./camfeed.sh" ||
      echo "(could not start the camera feed)"
  fi
else
  echo "(no camera status - image without cam_0, or camera not connected)"
fi
