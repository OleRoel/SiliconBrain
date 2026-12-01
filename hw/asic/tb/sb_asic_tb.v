// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// Self-checking testbench for sb_asic_top (RTL or gate-level netlist).
//
// Runs the golden vectors from nn-train through the SPI interface:
// packed input writes, START, poll STATUS, then ID / NET_HASH / CYCLES /
// ARGMAX and all outputs of the run's buffer are checked bit-exact.
//   +golden=<file>  hex file from golden2hex.py (default golden.hex)
//   +vectors=<n>    number of vectors to run (default: all)
`timescale 1ns/1ps
module sb_asic_tb;
  localparam CLK_HALF = 12.5;   // 40 MHz
  localparam SCK_DIV  = 10;     // SCK = clk / SCK_DIV

  reg clk = 1'b0, rst_n = 1'b0;
  reg sck = 1'b0, cs_n = 1'b1, mosi = 1'b0;
  wire miso;
  always #(CLK_HALF) clk = ~clk;

  sb_asic_top dut (
    .clk(clk), .rst_n(rst_n),
    .spi_sck(sck), .spi_cs_n(cs_n), .spi_mosi(mosi), .spi_miso(miso)
  );

  reg [31:0] mem [0:65535];
  integer errors = 0;

  task half_sck;
    repeat (SCK_DIV / 2) @(posedge clk);
  endtask

  // One 56-bit frame; mode 0: MOSI changes while SCK is low, both sides
  // sample on the rising edge.
  task xfer(input wr, input [11:0] addr, input [31:0] wdata, output [31:0] rdata);
    reg [55:0] tx;
    integer b;
    begin
      tx = {wr, 3'b000, addr, 8'h00, wdata};
      rdata = 32'd0;
      cs_n = 1'b0;
      half_sck;
      for (b = 55; b >= 0; b = b - 1) begin
        mosi = tx[b];
        half_sck;
        sck = 1'b1;
        if (b < 32) rdata = {rdata[30:0], miso};
        half_sck;
        sck = 1'b0;
      end
      half_sck;
      cs_n = 1'b1;
      half_sck;
      half_sck;
    end
  endtask

  task wr32(input [11:0] addr, input [31:0] d);
    reg [31:0] dummy;
    xfer(1'b1, addr, d, dummy);
  endtask

  task rd32(input [11:0] addr, output [31:0] d);
    xfer(1'b0, addr, 32'd0, d);
  endtask

  task expect(input [11:0] addr, input [31:0] exp, input integer vec);
    reg [31:0] got;
    begin
      rd32(addr, got);
      if (got !== exp) begin
        errors = errors + 1;
        $display("vector %0d: addr 0x%03x got 0x%08x expected 0x%08x", vec, addr, got, exp);
      end
    end
  endtask

  integer nvec, nin, nout, k, i, base, buf_, polls;
  reg [31:0] hash, cycles, st;
  reg [8*256-1:0] golden;

  initial begin
    if (!$value$plusargs("golden=%s", golden)) golden = "golden.hex";
    $readmemh(golden, mem);
    hash = mem[0]; cycles = mem[1]; nvec = mem[2]; nin = mem[3]; nout = mem[4];
    if ($value$plusargs("vectors=%d", k) && k < nvec) nvec = k;
    $display("golden: hash 0x%08x, %0d inputs, %0d outputs, %0d cycles, running %0d vectors",
             hash, nin, nout, cycles, nvec);

    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (5) @(posedge clk);

    expect(12'h000, 32'h4E4E4334, 0);   // ID "NNC4"
    expect(12'h003, hash, 0);

    for (k = 0; k < nvec; k = k + 1) begin
      base = 5 + k * (nin + nout + 1);
      buf_ = k % 2;                       // FILL starts at 0 and toggles per START
      for (i = 0; i < nin; i = i + 2)
        wr32(12'hC00 + i / 2, {mem[base + i + 1][15:0], mem[base + i][15:0]});
      wr32(12'h001, 32'd1);               // START
      polls = 0;
      st = 32'd1;
      while (st[0]) begin
        rd32(12'h002, st);
        polls = polls + 1;
      end
      expect(12'h007, cycles, k + 1);
      expect(12'h008 + buf_, mem[base + nin + nout], k + 1);
      expect(12'h00A, k + 1, k + 1);       // DONE_COUNT
      for (i = 0; i < nout; i = i + 1)
        expect(12'h800 + 12'h200 * buf_ + i, mem[base + nin + i], k + 1);
      $display("vector %0d done (argmax %0d, %0d status polls), errors so far %0d",
               k + 1, mem[base + nin + nout], polls, errors);
    end

    if (errors == 0) $display("PASS: %0d/%0d vectors bit-exact", nvec, nvec);
    else             $display("FAIL: %0d mismatches", errors);
    $finish;
  end
endmodule
