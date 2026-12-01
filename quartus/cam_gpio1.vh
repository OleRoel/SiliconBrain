// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// TRDB-D5M camera on GPIO1 (JP2, pin 1 at the LED end) -> cam_0 (hw/cam).
// Inserted into the soc_inst port list of golden_top.v by quartus/build_ghrd.sh.
// D5M header pin n = GPIO1_D[n-1] (n = 1..10), GPIO1_D[n-3] (n = 13..28).
.cam_d5m_pixclk                            (GPIO1_D[0]),
.cam_d5m_d                                 ({GPIO1_D[1],  GPIO1_D[3],  GPIO1_D[4],  GPIO1_D[5],
                                             GPIO1_D[6],  GPIO1_D[7],  GPIO1_D[8],  GPIO1_D[9],
                                             GPIO1_D[10], GPIO1_D[11], GPIO1_D[12], GPIO1_D[13]}),
.cam_d5m_xclkin                            (GPIO1_D[16]),
.cam_d5m_reset_n                           (GPIO1_D[17]),
.cam_d5m_trigger                           (GPIO1_D[19]),
.cam_d5m_lval                              (GPIO1_D[21]),
.cam_d5m_fval                              (GPIO1_D[22]),
.cam_d5m_sdata                             (GPIO1_D[23]),
.cam_d5m_sclk                              (GPIO1_D[24]),
