#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Ein echtes Kamerabild aufnehmen, holen, durchsuchen:
#   grab_one.sh NAME "Beschreibung" [Ziffern]
# speichert search/grabs/real/NAME.pgm, haengt "NAME;Ziffern;Beschreibung" an labels.csv,
# schreibt search/frames/real/NAME.png mit den Kaesten
set -eu
cd "$(dirname "$0")/../.."             # SiliconBrain/pytorch
NAME=$1; DESC=$2; DIGITS=${3:-}
BOARD=${BOARD:-terasic@192.168.1.100}
D=search/grabs/real
ssh "$BOARD" "cd ~/nncore && sudo ./nncore cam grab /tmp/$NAME.pgm" >&2
scp -q "$BOARD:/tmp/$NAME.pgm" "$D/$NAME.pgm"
grep -v "^$NAME;" "$D/labels.csv" 2>/dev/null > "$D/labels.tmp" || true
echo "$NAME;$DIGITS;$DESC" >> "$D/labels.tmp"; mv "$D/labels.tmp" "$D/labels.csv"
uv run python search/scripts/detect_frames.py search/runs/realbal8.pt "$D/$NAME.pgm" --margin 384 \
    --out search/frames/real --png 2>&1 | tail -1
