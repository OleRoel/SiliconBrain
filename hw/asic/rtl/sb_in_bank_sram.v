// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// ASIC replacement for the Clash module nn_in_bank (generated with
// `nn-train generate --sram-banks`): one input bank of up to 1024 x 16 bit in
// one OpenRAM macro sky130_sram_2kbyte_1rw1r_32x512_8 (512 x 32 bit).
//
// Row r lives in word r[9:1], half r[0] (0 = bits 15..0). Port 0 only writes
// (byte mask selects the half), port 1 reads every cycle. Like Clash's
// blockRam, rd_data is the row addressed in the previous cycle: the macro
// registers addr1 on the rising edge and drives dout1 after the falling edge.
// The macro has no reset/init, so rows the host never wrote read as X/garbage
// (the Clash bank is zero-initialised); a read and a write of the same word in
// one cycle only happen for bus writes while idle, whose read data is unused.
`timescale 1ns/1ps
module nn_in_bank (
  input  wire        clk,
  input  wire [15:0] rd_row,
  input  wire        wr_en,
  input  wire [15:0] wr_row,
  input  wire [15:0] wr_data,
  output wire [15:0] rd_data
);
  wire [31:0] dout0_unused;
  wire [31:0] dout1;
  reg         rd_hi;

  always @(posedge clk) rd_hi <= rd_row[0];

  sky130_sram_2kbyte_1rw1r_32x512_8 sram (
    .clk0(clk), .csb0(~wr_en), .web0(1'b0),
    .wmask0(wr_row[0] ? 4'b1100 : 4'b0011),
    .addr0(wr_row[9:1]), .din0({wr_data, wr_data}), .dout0(dout0_unused),
    .clk1(clk), .csb1(1'b0), .addr1(rd_row[9:1]), .dout1(dout1)
  );

  assign rd_data = rd_hi ? dout1[31:16] : dout1[15:0];
endmodule
