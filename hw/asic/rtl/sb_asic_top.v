// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// SiliconBrain ASIC top: generated nn_core behind an SPI slave.
//
// One clock (clk). rst_n is asynchronous, active low; it is released
// synchronously and drives the core's synchronous reset. See sb_spi_avmm.v
// for the SPI frame format (SCK at most clk/10). The register map is the one
// of the core (nn/clash/NN/Engine.hs), addressed in 32-bit words.
`timescale 100fs/100fs  // same as the Clash-generated nn_core.v
module sb_asic_top (
  input  wire clk,
  input  wire rst_n,
  input  wire spi_sck,
  input  wire spi_cs_n,
  input  wire spi_mosi,
  output wire spi_miso
);
  reg [1:0] rst_sync;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) rst_sync <= 2'b00;
    else        rst_sync <= {rst_sync[0], 1'b1};
  wire rst = ~rst_sync[1];

  wire [11:0] avs_address;
  wire        avs_read, avs_write;
  wire [31:0] avs_writedata, avs_readdata;

  sb_spi_avmm u_spi (
    .clk(clk), .rst(rst),
    .spi_sck(spi_sck), .spi_cs_n(spi_cs_n), .spi_mosi(spi_mosi), .spi_miso(spi_miso),
    .avs_address(avs_address), .avs_read(avs_read), .avs_write(avs_write),
    .avs_writedata(avs_writedata), .avs_readdata(avs_readdata)
  );

  nn_core u_core (
    .clk(clk), .reset(rst),
    .avs_address(avs_address), .avs_read(avs_read), .avs_write(avs_write),
    .avs_writedata(avs_writedata), .avs_readdata(avs_readdata)
  );
endmodule
