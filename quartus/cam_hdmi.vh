// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// HDMI preview: ADV7513 (cam_0.hdmi) and its pixel clock PLL (hdmi_pll in qsys_top).
// Inserted into the soc_inst port list of golden_top.v by quartus/build_ghrd.sh.
.cam_hdmi_d                                (HDMI_TX_D),
.cam_hdmi_de                               (HDMI_TX_DE),
.cam_hdmi_hs                               (HDMI_TX_HS),
.cam_hdmi_vs                               (HDMI_TX_VS),
.cam_hdmi_scl                              (HDMI_I2C_SCL),
.cam_hdmi_sda                              (HDMI_I2C_SDA),
.cam_hdmi_int_n                            (HDMI_TX_INT),
.hdmi_refclk_clk                           (CLOCK0_50),
.hdmi_pll_reset_reset                      (ninit_done),
.hdmi_tx_clk_clk                           (HDMI_TX_CLK),
