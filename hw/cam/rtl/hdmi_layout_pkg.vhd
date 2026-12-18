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
-- An info box left of the network window (camera columns 0..92, also unseen
-- by the network), bottom-aligned with the window: three rows of a small
-- label (5 x 7 at 1x) over a value (5 x 7 at 2x), all measured in hardware:
--   INFERENZ          nn_core's CYCLES of the last camera inference, in us
--   KAMERABILD        the time between two camera frames, in ms
--   INFERENZEN/BILD   how many such inferences fit into one camera frame
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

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
    constant INFO_W    : natural := 93;    -- info box: columns 0 .. INFO_W - 1
    constant INFO_Y    : natural := 366;   -- rows INFO_Y .. INFO_Y + INFO_H - 1
    constant INFO_H    : natural := 98;
    constant INFO_TX   : natural := 2;     -- text column
    constant INFO_PITCH : natural := 32;   -- one label + value row
    constant INFO_LDY  : natural := 4;     -- label lines LDY .. LDY + 6 of a row (1x, pitch 6)
    constant INFO_VDY  : natural := 14;    -- value lines VDY .. VDY + 13 of a row (2x, pitch 12)
    constant INFO_LCH  : natural := 15;    -- label characters
    constant INFO_VCH  : natural := 7;     -- value characters

    subtype rgb_t is std_logic_vector(23 downto 0);   -- R(23:16) G(15:8) B(7:0)
    constant C_BLACK : rgb_t := x"000000";
    constant C_PANEL : rgb_t := x"141820";
    constant C_FRAME : rgb_t := x"606060";
    constant C_ON    : rgb_t := x"30D030";   -- window border with FEED on, winning bar
    constant C_OFF   : rgb_t := x"808080";   -- window border with FEED off, dash
    constant C_BAR   : rgb_t := x"5070A0";
    constant C_LABEL : rgb_t := x"A0A0A0";
    constant C_TEXT  : rgb_t := x"FFFFFF";

    -- 5 x 7 font, glyphs 0..9, a dash (10), a question mark (11) and the
    -- characters of the info box; row r of glyph g is FONT(7 g + r), bit 4 =
    -- left column.
    constant GLYPH_DASH  : natural := 10;
    constant GLYPH_QUEST : natural := 11;
    constant G_SPACE : natural := 12;
    constant G_COMMA : natural := 13;
    constant G_SLASH : natural := 14;
    constant G_MU    : natural := 15;
    constant G_SM     : natural := 16;
    constant G_SS     : natural := 17;
    constant G_A : natural := 18;  constant G_B : natural := 19;  constant G_D : natural := 20;
    constant G_E : natural := 21;  constant G_F : natural := 22;  constant G_I : natural := 23;
    constant G_K : natural := 24;  constant G_L : natural := 25;  constant G_M : natural := 26;
    constant G_N : natural := 27;  constant G_R : natural := 28;  constant G_Z : natural := 29;
    constant GLYPH_LAST : natural := 29;
    subtype glyph_t is natural range 0 to GLYPH_LAST;
    type font_t is array (0 to 7 * GLYPH_LAST + 6) of std_logic_vector(4 downto 0);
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
        "01110", "10001", "00001", "00010", "00100", "00000", "00100",   -- ?
        "00000", "00000", "00000", "00000", "00000", "00000", "00000",   -- space
        "00000", "00000", "00000", "00000", "01100", "00100", "01000",   -- ,
        "00001", "00010", "00010", "00100", "01000", "01000", "10000",   -- /
        "00000", "00000", "10001", "10001", "10011", "11101", "10000",   -- mu
        "00000", "00000", "11010", "10101", "10101", "10101", "10101",   -- m
        "00000", "00000", "01111", "10000", "01110", "00001", "11110",   -- s
        "01110", "10001", "10001", "11111", "10001", "10001", "10001",   -- A
        "11110", "10001", "10001", "11110", "10001", "10001", "11110",   -- B
        "11100", "10010", "10001", "10001", "10001", "10010", "11100",   -- D
        "11111", "10000", "10000", "11110", "10000", "10000", "11111",   -- E
        "11111", "10000", "10000", "11110", "10000", "10000", "10000",   -- F
        "01110", "00100", "00100", "00100", "00100", "00100", "01110",   -- I
        "10001", "10010", "10100", "11000", "10100", "10010", "10001",   -- K
        "10000", "10000", "10000", "10000", "10000", "10000", "11111",   -- L
        "10001", "11011", "10101", "10101", "10001", "10001", "10001",   -- M
        "10001", "10001", "11001", "10101", "10011", "10001", "10001",   -- N
        "11110", "10001", "10001", "11110", "10100", "10010", "10001",   -- R
        "11111", "00001", "00010", "00100", "01000", "10000", "11111"    -- Z
    );

    -- the info box's labels, INFO_LCH glyphs each (row 0, 1, 2)
    type label_t is array (0 to INFO_LCH - 1) of glyph_t;
    type labels_t is array (0 to 2) of label_t;
    constant INFO_LABELS : labels_t := (
        (G_I, G_N, G_F, G_E, G_R, G_E, G_N, G_Z, others => G_SPACE),
        (G_K, G_A, G_M, G_E, G_R, G_A, G_B, G_I, G_L, G_D, others => G_SPACE),
        (G_I, G_N, G_F, G_E, G_R, G_E, G_N, G_Z, G_E, G_N, G_SLASH, G_B, G_I, G_L, G_D)
    );
    -- a value row: INFO_VCH glyphs
    type value_t is array (0 to INFO_VCH - 1) of glyph_t;
    type values_t is array (0 to 2) of value_t;
    type digits_t is array (0 to 9) of natural range 0 to 9;   -- decimal, digit 0 = ones

    -- the value rows as the hardware formats them (hdmi_preview, testbench model):
    --   cycles c of nn_core, in units of 10 ns (to_10ns; 100 MHz: c itself), in us, three digits: "d,dd us" (c < 1000),
    --   "dd,d us", "ddd us" (c < 100000), else "--- us"; 0: "-"
    --   frame period p, in units of 10 ns likewise, in ms: "d,dd ms" (p < 10^6), "dd,d ms",
    --   "ddd ms" (p < 10^8), else "--- ms"; 0: "-"
    --   n = floor(p / c), left-aligned without leading zeros, up to 7 digits (else "---");
    --   "-" if c or p is 0. c and p are saturated at 2^30 - 1 first.
    function fmt_time(d : digits_t; v_zero : boolean; scale : natural; unit : glyph_t) return value_t;
    function fmt_count(d : digits_t; v_zero : boolean) return value_t;

    -- cycles of a clock of clk_hz (at least 100 MHz) in units of 10 ns, rounded down
    function to_10ns(c : unsigned(29 downto 0); clk_hz : positive) return unsigned;

    function glyph_bit(g, row, col : natural) return std_logic;
end package hdmi_layout_pkg;

package body hdmi_layout_pkg is
    function to_10ns(c : unsigned(29 downto 0); clk_hz : positive) return unsigned is
        constant K : natural := integer(65536.0 * 1.0e8 / real(clk_hz));
        variable p : unsigned(46 downto 0);
    begin
        p := c * to_unsigned(K, 17);
        return p(45 downto 16);
    end function;

    function glyph_bit(g, row, col : natural) return std_logic is
        variable bits : std_logic_vector(4 downto 0);
    begin
        bits := FONT(g * 7 + row);
        return bits(4 - col);
    end function;

    -- scale: position of the unit's decimal point in d (2 for us from units
    -- of 10 ns, 5 for ms); the three leading digits from d(scale + 2) down
    function fmt_time(d : digits_t; v_zero : boolean; scale : natural; unit : glyph_t) return value_t is
        variable v : value_t := (others => G_SPACE);
        variable top : natural := 0;    -- index of the leading nonzero digit
    begin
        if v_zero then
            v(0) := GLYPH_DASH;
            return v;
        end if;
        for i in 0 to 9 loop
            if d(i) /= 0 then top := i; end if;
        end loop;
        if top > scale + 2 then
            v(0) := GLYPH_DASH; v(1) := GLYPH_DASH; v(2) := GLYPH_DASH;
            v(4) := unit; v(5) := G_SS;
        elsif top = scale + 2 then          -- ddd
            v(0) := d(scale + 2); v(1) := d(scale + 1); v(2) := d(scale);
            v(4) := unit; v(5) := G_SS;
        elsif top = scale + 1 then          -- dd,d
            v(0) := d(scale + 1); v(1) := d(scale); v(2) := G_COMMA; v(3) := d(scale - 1);
            v(5) := unit; v(6) := G_SS;
        else                                -- d,dd
            v(0) := d(scale); v(1) := G_COMMA; v(2) := d(scale - 1); v(3) := d(scale - 2);
            v(5) := unit; v(6) := G_SS;
        end if;
        return v;
    end function;

    function fmt_count(d : digits_t; v_zero : boolean) return value_t is
        variable v : value_t := (others => G_SPACE);
        variable top : natural := 0;
    begin
        if v_zero then
            v(0) := GLYPH_DASH;
            return v;
        end if;
        for i in 0 to 9 loop
            if d(i) /= 0 then top := i; end if;
        end loop;
        if top > 6 then
            v(0) := GLYPH_DASH; v(1) := GLYPH_DASH; v(2) := GLYPH_DASH;
            return v;
        end if;
        for k in 0 to 6 loop
            if k <= top then v(k) := d(top - k); end if;
        end loop;
        return v;
    end function;
end package body hdmi_layout_pkg;
