# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# TRDB-D5M camera on GPIO1 (cam_0 in qsys_top, hw/cam/rtl/cam_nn.vhd).
# Added to the GHRD project by quartus/build_ghrd.sh.
#
# PIXCLK = 37.5 MHz (sensor PLL, XCLKIN 25 MHz), constrained for the sensor
# maximum of 96 MHz like hw/cam/syn/cam_test.sdc. The PIXCLK logic reaches
# the 100 MHz system clock only through toggle handshakes with hold
# registers and a dual-clock RAM (d5m_gray28.vhd, d5m_frame_stats.vhd), so
# the clock is cut from all others (a single -group means "from everything").
create_clock -name d5m_pixclk -period 10.416 [get_ports {GPIO1_D[0]}]
set_clock_groups -asynchronous -group [get_clocks {d5m_pixclk}]

# Video inputs (D[11:0] = GPIO1_D[1,3..13], LVAL, FVAL): sampled on the falling
# PIXCLK edge, half a PIXCLK period (13 ns) after the sensor changed them. XCLKIN,
# RESET_N, TRIGGER and the I2C pins (SDATA, SCLK) are slow or static.
set_false_path -from [get_ports {GPIO1_D[1] GPIO1_D[3] GPIO1_D[4] GPIO1_D[5] GPIO1_D[6] GPIO1_D[7] GPIO1_D[8] GPIO1_D[9] GPIO1_D[10] GPIO1_D[11] GPIO1_D[12] GPIO1_D[13] GPIO1_D[21] GPIO1_D[22] GPIO1_D[23]}]
set_false_path -to   [get_ports {GPIO1_D[16] GPIO1_D[17] GPIO1_D[19] GPIO1_D[23] GPIO1_D[24]}]
