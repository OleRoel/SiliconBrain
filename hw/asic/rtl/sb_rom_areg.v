// SPDX-FileCopyrightText: 2026 Ole Roel
// SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
// ASIC replacement for the Clash module nn_rom_areg (generated for
// `nn-train generate --rom-split LO`): the address register of one column of
// the two-stage weight ROM (NN.Engine.romSplit). The core instantiates one per
// column, all with the same d, so that each address bit only drives one
// column's decode instead of all of them.
//
// Yosys' opt_merge would merge identical built-in flip-flops back into one
// (a (* keep *) on the reg does not stop it), so for synthesis the flops are
// sky130 standard cells: opt_merge only merges Yosys' own cell types.
// Simulation (iverilog, no SYNTHESIS define) uses a plain register, which
// like Clash's `delay ... 0` starts at 0 and has no reset.
`timescale 1ns/1ps
// col is the column number (a constant per instance, unused here): it only
// keeps Clash from sharing the identical calls into one register.
module nn_rom_areg #(parameter W = 8) (
  input  wire         clk,
  input  wire [7:0]   col,
  input  wire [W-1:0] d,
  output wire [W-1:0] q
);
`ifdef SYNTHESIS
  genvar i;
  generate
    for (i = 0; i < W; i = i + 1) begin : ff
      sky130_fd_sc_hd__dfxtp_1 r (.CLK(clk), .D(d[i]), .Q(q[i]));
    end
  endgenerate
`else
  reg [W-1:0] r = {W{1'b0}};
  always @(posedge clk) r <= d;
  assign q = r;
`endif
endmodule
