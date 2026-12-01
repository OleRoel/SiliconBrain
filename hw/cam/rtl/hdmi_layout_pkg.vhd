-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Video timing, screen layout, colours and font of the HDMI preview
-- (hdmi_preview.vhd). The testbench uses the same package for its model.
--
-- 640x480 @ 60 Hz, CEA-861 VIC 1 (25.2 MHz, 800 x 525, both syncs negative).
-- A line starts with the 640 active pixels; VSYNC edges coincide with the
-- HSYNC leading edge.
--
-- The camera image fills the screen 1:1 (camera pixel = screen pixel, from
-- a 320x240 frame buffer at 2x). The panel on the right covers the strip
-- right of the network window (camera columns 548..639), which the network
-- never sees:
--   network input  28 x 28 at 3x, y 16..99      (what nn_core got, ink = white)
--   result digit   5 x 7 font at 8x, y 112..167 (dash while FEED is off)
--   scores 0..9    10 rows of 28 lines from y 184: label + bar, 4 px per 1.0
library ieee;
use ieee.std_logic_1164.all;

package hdmi_layout_pkg is
    constant H_ACTIVE : natural := 640;
    constant H_FP     : natural := 16;
    constant H_SYNC   : natural := 96;
    constant H_TOTAL  : natural := 800;   -- back porch 48
    constant V_ACTIVE : natural := 480;
    constant V_FP     : natural := 10;
    constant V_SYNC   : natural := 2;
    constant V_TOTAL  : natural := 525;   -- back porch 33
    constant HS_START : natural := H_ACTIVE + H_FP;
    constant VS_START : natural := V_ACTIVE + V_FP;

    constant PANEL_X   : natural := 548;
    constant NET_X     : natural := 552;
    constant NET_Y     : natural := 16;
    constant NET_SCALE : natural := 3;
    constant NET_SIZE  : natural := 28 * NET_SCALE;
    constant DIG_X     : natural := 574;
    constant DIG_Y     : natural := 112;
    constant DIG_SCALE : natural := 8;
    constant BAR_Y     : natural := 184;
    constant BAR_PITCH : natural := 28;
    constant LBL_X     : natural := 553;   -- 5 x 7 at 2x, lines LBL_DY .. LBL_DY + 13 of a row
    constant LBL_DY    : natural := 7;
    constant BAR_X     : natural := 568;   -- lines BAR_DY .. BAR_DY + BAR_H - 1 of a row
    constant BAR_DY    : natural := 8;
    constant BAR_H     : natural := 12;
    constant BAR_LEN   : natural := 64;    -- full bar = score 16.0
    constant BAR_SHIFT : natural := 6;     -- bar length = Q8.8 score / 2^6

    subtype rgb_t is std_logic_vector(23 downto 0);   -- R(23:16) G(15:8) B(7:0)
    constant C_BLACK : rgb_t := x"000000";
    constant C_PANEL : rgb_t := x"141820";
    constant C_FRAME : rgb_t := x"606060";
    constant C_ON    : rgb_t := x"30D030";   -- window border with FEED on, winning bar
    constant C_OFF   : rgb_t := x"808080";   -- window border with FEED off, dash
    constant C_BAR   : rgb_t := x"5070A0";
    constant C_LABEL : rgb_t := x"A0A0A0";
    constant C_TEXT  : rgb_t := x"FFFFFF";

    -- 5 x 7 font, glyphs 0..9, a dash (10) and a question mark (11); row r of
    -- glyph g is FONT(7 g + r), bit 4 = left column.
    constant GLYPH_DASH  : natural := 10;
    constant GLYPH_QUEST : natural := 11;
    type font_t is array (0 to 83) of std_logic_vector(4 downto 0);
    constant FONT : font_t := (
        "01110", "10001", "10011", "10101", "11001", "10001", "01110",   -- 0
        "00100", "01100", "00100", "00100", "00100", "00100", "01110",   -- 1
        "01110", "10001", "00001", "00010", "00100", "01000", "11111",   -- 2
        "11111", "00010", "00100", "00010", "00001", "10001", "01110",   -- 3
        "00010", "00110", "01010", "10010", "11111", "00010", "00010",   -- 4
        "11111", "10000", "11110", "00001", "00001", "10001", "01110",   -- 5
        "00110", "01000", "10000", "11110", "10001", "10001", "01110",   -- 6
        "11111", "00001", "00010", "00100", "01000", "01000", "01000",   -- 7
        "01110", "10001", "10001", "01110", "10001", "10001", "01110",   -- 8
        "01110", "10001", "10001", "01111", "00001", "00010", "01100",   -- 9
        "00000", "00000", "00000", "11111", "00000", "00000", "00000",   -- dash
        "01110", "10001", "00001", "00010", "00100", "00000", "00100"    -- ?
    );

    function glyph_bit(g, row, col : natural) return std_logic;
end package hdmi_layout_pkg;

package body hdmi_layout_pkg is
    function glyph_bit(g, row, col : natural) return std_logic is
        variable bits : std_logic_vector(4 downto 0);
    begin
        bits := FONT(g * 7 + row);
        return bits(4 - col);
    end function;
end package body hdmi_layout_pkg;
