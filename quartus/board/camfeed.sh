#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Start live camera classification (or, for a network with 11 outputs, the
# whole-image search) on the DE25-Nano (run at boot by
# nncore-camfeed.service, as root): FEED, CENTER, SCALE and THRESHOLD are off
# after every FPGA configuration, so the image from QSPI flash classifies
# nothing until they are set - as make deploy does at its end.
# Env: CAM_THRESHOLD (default 96), CAM_SCALE (on|off, default on),
#      CAM_AUTOEXP (1 = set the exposure so that white is not saturated, default 1),
#      CAM_MULTI (on|off: read digits side by side as a number, default on; one digit
#      behaves as without),
#      CAM_MIN_RANGE (smallest stretch range in 12-bit levels, default 1024: an empty,
#      flat-field corrected page stays white instead of showing amplified noise).
# A flat-field calibration saved next to it (flatfield.txt, from
# 'nncore cam flatfield calibrate flatfield.txt' with a white page in front of
# the camera) is loaded and switched on: the gains are lost at every FPGA
# configuration.
set -eu
cd "$(dirname "$0")"
if ! ./nncore cam status >/dev/null 2>&1; then
  echo "camfeed: no camera block or no nn_core in this FPGA image, nothing to start"
  exit 0
fi
if [ "${CAM_AUTOEXP:-1}" = 1 ]; then
  ./nncore cam autoexposure || echo "camfeed: autoexposure failed, exposure unchanged"
fi
./nncore cam levels auto "${CAM_MIN_RANGE:-1024}"
./nncore cam threshold "${CAM_THRESHOLD:-96}"
./nncore cam center on
./nncore cam scale "${CAM_SCALE:-on}"
./nncore cam multi "${CAM_MULTI:-on}"
if [ -f flatfield.txt ]; then
  ./nncore cam flatfield load flatfield.txt
fi
# a 784 -> 11 network (digits + background) is the whole-image search's
if ./nncore info | grep -q "784 inputs -> 11 outputs"; then
  ./nncore cam search on
else
  ./nncore cam start
fi
./nncore info | grep network
