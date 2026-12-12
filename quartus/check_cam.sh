#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Standalone synthesis + fit + timing of the camera component cam_nn
# (hw/cam/rtl) on the DE25-Nano device, without the GHRD: Avalon ports as
# virtual pins, camera and HDMI transmitter on their real pins, clk at
# 100 MHz, the video clock vclk at 25.2 MHz on the CLOCK0_50 pin (in the
# GHRD it comes from hdmi_pll), PIXCLK constrained for the sensor maximum of
# 96 MHz. Compiled as VHDL-93 like in the GHRD.
#
# Usage: quartus/check_cam.sh [work-dir]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:-$ROOT/build/cam_check}
mkdir -p "$WORK"
cd "$WORK"

{
  echo 'set_global_assignment -name FAMILY "Agilex 5"'
  echo 'set_global_assignment -name DEVICE A5EB013BB23BE4SCS'
  echo 'set_global_assignment -name TOP_LEVEL_ENTITY cam_nn'
  echo 'set_global_assignment -name VHDL_INPUT_VERSION VHDL_1993'
  echo 'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files'
  echo 'set_global_assignment -name SDC_FILE cam_check.sdc'
  for f in i2c_byte_engine d5m_i2c_config d5m_frame_stats d5m_gray28 cam_nn_feeder \
           hdmi_layout_pkg d5m_preview_buf hdmi_preview adv7513_config cam_search_pkg d5m_levels cam_search cam_nn; do
    echo "set_global_assignment -name VHDL_FILE $ROOT/hw/cam/rtl/$f.vhd"
  done
  echo 'set_instance_assignment -name VIRTUAL_PIN ON -to reset'
  echo 'set_instance_assignment -name VIRTUAL_PIN ON -to avs_*'
  echo 'set_instance_assignment -name VIRTUAL_PIN ON -to avm_*'
  echo 'set_location_assignment PIN_BF23 -to clk'
  echo 'set_location_assignment PIN_DJ35 -to vclk'
  # D5M pins as in hw/cam/syn/cam_test.qsf (GPIO1)
  echo 'set_location_assignment PIN_BV14 -to d5m_pixclk'
  i=11
  for p in CG26 CD23 CG23 CE14 CA23 CH16 CV16 CH14 CR6 CH11 CV6 CR14; do
    echo "set_location_assignment PIN_$p -to d5m_d[$i]"
    i=$((i - 1))
  done
  echo 'set_location_assignment PIN_CV19 -to d5m_xclkin'
  echo 'set_location_assignment PIN_CV11 -to d5m_reset_n'
  echo 'set_location_assignment PIN_DJ3 -to d5m_trigger'
  echo 'set_location_assignment PIN_DN2 -to d5m_lval'
  echo 'set_location_assignment PIN_CV4 -to d5m_fval'
  echo 'set_location_assignment PIN_DD3 -to d5m_sdata'
  echo 'set_location_assignment PIN_CE11 -to d5m_sclk'
  # ADV7513 (DE25-Nano user manual, Table 3-13): HDMI_TX_D[0..23], DE, HS, VS, I2C, INT
  i=0
  for p in AV19 AT11 BE11 AV14 AT19 AT14 AV16 AV11 BH11 BE14 BE19 BH14 \
           BV6 BJ23 BV4 BU23 BH16 DA1 BH19 CP2 CM1 DA2 CP1 CU2; do
    echo "set_location_assignment PIN_$p -to hdmi_d[$i]"
    i=$((i + 1))
  done
  echo 'set_location_assignment PIN_CJ2 -to hdmi_de'
  echo 'set_location_assignment PIN_BR11 -to hdmi_hs'
  echo 'set_location_assignment PIN_BR14 -to hdmi_vs'
  echo 'set_location_assignment PIN_BT1 -to hdmi_scl'
  echo 'set_location_assignment PIN_BW2 -to hdmi_sda'
  echo 'set_location_assignment PIN_CF2 -to hdmi_int_n'
  echo 'set_instance_assignment -name IO_STANDARD "3.3-V LVCMOS" -to clk'
  echo 'set_instance_assignment -name IO_STANDARD "1.1-V" -to vclk'
  echo 'set_instance_assignment -name IO_STANDARD "3.3-V LVCMOS" -to d5m_*'
  echo 'set_instance_assignment -name IO_STANDARD "3.3-V LVCMOS" -to hdmi_*'
  echo 'set_instance_assignment -name WEAK_PULL_UP_RESISTOR ON -to d5m_sdata'
  echo 'set_instance_assignment -name WEAK_PULL_UP_RESISTOR ON -to hdmi_sda'
  echo 'set_instance_assignment -name WEAK_PULL_UP_RESISTOR ON -to hdmi_int_n'
} > cam_check.qsf
echo 'PROJECT_REVISION = "cam_check"' > cam_check.qpf
cat > cam_check.sdc <<'EOF'
create_clock -name clk -period 10.000 [get_ports clk]
create_clock -name vclk -period 39.683 [get_ports vclk]
create_clock -name d5m_pixclk -period 10.416 [get_ports d5m_pixclk]
set_clock_groups -asynchronous -group {clk} -group {vclk} -group {d5m_pixclk}
derive_clock_uncertainty
set_false_path -from [get_ports {d5m_d[*] d5m_fval d5m_lval d5m_sdata hdmi_sda hdmi_int_n}]
set_false_path -to   [get_ports {d5m_xclkin d5m_reset_n d5m_trigger d5m_sclk d5m_sdata}]
set_false_path -to   [get_ports {hdmi_d[*] hdmi_de hdmi_hs hdmi_vs hdmi_scl hdmi_sda}]
EOF

# Full logs in $WORK/<tool>.log; only errors and summaries are printed.
run() {
    tool=$1; pattern=$2
    if ! "$tool" cam_check > "$tool.log" 2>&1; then
        grep -E "^Error" "$tool.log" | head -20
        echo "$tool failed, see $WORK/$tool.log" >&2
        exit 1
    fi
    grep -E "$pattern" "$tool.log" || true
}
run quartus_syn "was successful"
run quartus_fit "was successful"
run quartus_sta "Worst-case (setup|hold) slack|was successful"
grep -E "Logic utilization|RAM Blocks|block memory|DSP" output_files/cam_check.fit.summary || true
