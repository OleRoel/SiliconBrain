# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Taktvorgabe fuer den Synthese-Check (100 MHz, typischer LWH2F-Takt).
# Im Gesamtdesign wird der Takt vom Platform-Designer-System vorgegeben;
# fuer das DE25-Top-Level zusaetzlich:
#   create_clock -name {CLK_50_FPGA} -period 20.000 [get_ports {CLK_50_FPGA}]
create_clock -name {clk} -period 10.000 [get_ports {clk}]
derive_clock_uncertainty
