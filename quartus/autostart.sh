#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Install (or remove) the boot-time start of live camera classification on the
# board: nncore-camfeed.service runs quartus/board/camfeed.sh, which sets
# threshold 96, centring and scaling and starts the feed (as make deploy does).
# With the image in QSPI flash (make flash) the board classifies after power-on
# without a laptop.
#
# Usage: quartus/autostart.sh [user@board] [--off]
#        (default terasic@192.168.1.100; needs nncore on the board: make deploy)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BOARD=terasic@192.168.1.100
OFF=0
for a in "$@"; do
  case "$a" in
    --off) OFF=1 ;;
    *) BOARD=$a ;;
  esac
done
DEST=/home/terasic/nncore
SVC=nncore-camfeed.service

if [ "$OFF" = 1 ]; then
  ssh "$BOARD" "sudo systemctl disable --now $SVC; sudo rm -f /etc/systemd/system/$SVC; sudo systemctl daemon-reload"
  echo "autostart removed"
  exit 0
fi
ssh "$BOARD" "test -x $DEST/nncore" || { echo "nncore not on the board - run 'make deploy' first" >&2; exit 1; }
scp "$ROOT/quartus/board/camfeed.sh" "$BOARD:$DEST/camfeed.sh"
# a flat-field calibration from the repo (make flatfield-get) for a board that has none
if [ -f "$ROOT/quartus/board/flatfield.txt" ] && ! ssh "$BOARD" "test -f $DEST/flatfield.txt"; then
  scp "$ROOT/quartus/board/flatfield.txt" "$BOARD:$DEST/flatfield.txt"
fi
scp "$ROOT/quartus/board/$SVC" "$BOARD:/tmp/$SVC"
ssh "$BOARD" "chmod +x $DEST/camfeed.sh && sudo mv /tmp/$SVC /etc/systemd/system/$SVC && sudo chown root:root /etc/systemd/system/$SVC && sudo systemctl daemon-reload && sudo systemctl enable $SVC"
echo "autostart installed: $SVC (runs at every boot; quartus/autostart.sh --off removes it)"
