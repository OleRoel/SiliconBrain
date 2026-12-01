# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# HDMI preview (cam_0 + hdmi_pll in qsys_top, hw/cam/rtl/hdmi_preview.vhd).
# Added to the GHRD project by quartus/build_ghrd.sh, after the IP files: the
# clocks of hdmi_pll (reference on CLOCK0_50, 25.2 MHz outputs) are created
# by the I/O PLL's own SDC.
#
# The video logic exchanges data with the 100 MHz and PIXCLK domains only
# through dual-clock RAMs and toggle handshakes with hold registers, so all
# hdmi_pll clocks are cut from the others (a single -group means "from
# everything", including the unrelated 50 MHz reference of the GHRD's PLL).
set_clock_groups -asynchronous -group [get_clocks {*hdmi_pll*}]

# Video outputs leave registers clocked by outclk0 (0 deg); HDMI_TX_CLK is
# outclk1 (180 deg), so the ADV7513 samples half a pixel (19.8 ns) after each
# change - far more than its 1.8 ns setup / 1.3 ns hold. I2C and INT are slow.
set_false_path -to   [get_ports {HDMI_TX_D[*] HDMI_TX_DE HDMI_TX_HS HDMI_TX_VS HDMI_TX_CLK}]
set_false_path -to   [get_ports {HDMI_I2C_SCL HDMI_I2C_SDA}]
set_false_path -from [get_ports {HDMI_I2C_SDA HDMI_TX_INT}]
