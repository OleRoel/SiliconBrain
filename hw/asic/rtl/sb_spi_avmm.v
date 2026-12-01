// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// SPI slave -> Avalon-MM master bridge for the ASIC top (single clock domain).
//
// SPI mode 0 (CPOL = 0, CPHA = 0), MSB first. SCK, CS_n and MOSI are
// oversampled in the clk domain (2-flop synchronisers), so SCK must be at
// most clk/10 (MISO changes about 4 clk after the SCK falling edge).
//
// Every frame is 56 bits while CS_n is low:
//   bits 55..40  header: bit 15 = 1 write / 0 read, bits 11..0 word address
//   bits 39..32  turnaround (ignored; gives the read time to complete)
//   bits 31..0   write: data from the host (MOSI)
//                read:  data to the host (MISO)
// The write is issued after the last bit; CS_n high aborts a frame.
// The core's slave has readLatency 1 and ignores avs_read, so the address is
// held until the next header.
`timescale 100fs/100fs  // same as the Clash-generated nn_core.v
module sb_spi_avmm (
  input  wire        clk,
  input  wire        rst,          // synchronous, active high
  input  wire        spi_sck,
  input  wire        spi_cs_n,
  input  wire        spi_mosi,
  output wire        spi_miso,
  output reg  [11:0] avs_address,
  output reg         avs_read,
  output reg         avs_write,
  output reg  [31:0] avs_writedata,
  input  wire [31:0] avs_readdata
);
  reg [1:0] sck_s, cs_s, mosi_s;
  reg       sck_d;
  always @(posedge clk) begin
    if (rst) begin
      sck_s  <= 2'b00;
      cs_s   <= 2'b11;
      mosi_s <= 2'b00;
      sck_d  <= 1'b0;
    end else begin
      sck_s  <= {sck_s[0], spi_sck};
      cs_s   <= {cs_s[0], spi_cs_n};
      mosi_s <= {mosi_s[0], spi_mosi};
      sck_d  <= sck_s[1];
    end
  end
  wire cs_n = cs_s[1];
  wire rise = sck_s[1] & ~sck_d;
  wire fall = ~sck_s[1] & sck_d;

  reg [5:0]  bitcnt;     // SCK rising edges seen in this frame
  reg [31:0] in_sr;
  reg [31:0] out_sr;
  reg        hdr_pending, wr_pending, is_wr, rd_p1;

  assign spi_miso = out_sr[31];

  always @(posedge clk) begin
    if (rst) begin
      bitcnt        <= 6'd0;
      in_sr         <= 32'd0;
      out_sr        <= 32'd0;
      hdr_pending   <= 1'b0;
      wr_pending    <= 1'b0;
      is_wr         <= 1'b0;
      rd_p1         <= 1'b0;
      avs_address   <= 12'd0;
      avs_read      <= 1'b0;
      avs_write     <= 1'b0;
      avs_writedata <= 32'd0;
    end else begin
      avs_read  <= 1'b0;
      avs_write <= 1'b0;
      rd_p1     <= avs_read;
      if (rd_p1)
        out_sr <= avs_readdata;

      if (cs_n) begin
        bitcnt      <= 6'd0;
        hdr_pending <= 1'b0;
        wr_pending  <= 1'b0;
      end else begin
        if (rise) begin
          in_sr  <= {in_sr[30:0], mosi_s[1]};
          bitcnt <= bitcnt + 6'd1;
          if (bitcnt == 6'd15) hdr_pending <= 1'b1;
          if (bitcnt == 6'd55) wr_pending  <= 1'b1;
        end
        // Bit 31 is on MISO from the load on; shift after the falling edges
        // that follow rising edges 25..55.
        if (fall && bitcnt > 6'd24 && bitcnt < 6'd56)
          out_sr <= {out_sr[30:0], 1'b0};
        if (hdr_pending) begin
          hdr_pending <= 1'b0;
          is_wr       <= in_sr[15];
          avs_address <= in_sr[11:0];
          avs_read    <= ~in_sr[15];
        end
        if (wr_pending) begin
          wr_pending    <= 1'b0;
          avs_write     <= is_wr;
          avs_writedata <= in_sr;
        end
      end
    end
  end
endmodule
