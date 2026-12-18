-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Window pyramid for the whole-image digit search (cam_search): block means
-- of the camera frame at five block sizes, built on the fly from the 2x2
-- Bayer quads of d5m_preview_buf (q = (R + G + G + B) / 16, 10 bit, one quad
-- per two PIXCLK cycles, rows of 320 quads top to bottom, x = 0 first).
--
--   level 0: B = 24, 12x12 quads, 26 x 20 blocks, (sum * 455) >> 16 (~ / 144;
--            the right 8 quads of a row are not used)
--   level 1: B = 16,  8x8 quads,  40 x 30 blocks, sum >> 6
--   level 2: B =  8,  4x4 quads,  80 x 60 blocks, sum >> 4
--   level 3: B =  4,  2x2 quads, 160 x 120 blocks, sum >> 2
--   level 4: B =  2,  the quads, 320 x 240
-- (pytorch/search/scripts/hw_model.py, level(), is the bit-exact model.)
--
-- Per level a row of column accumulators (one per block column): the quads of
-- a block row are summed in h, at the last quad of a block that sum goes into
-- the block column's accumulator (replacing it on the first quad row of the
-- block), and on the last quad row the block's mean is written to the level
-- RAM at by * NX + bx instead.
-- The level RAMs are written on PIXCLK and read on clk. Each level is split
-- into eight banks by block column (bx mod 8, word by * NQ + bx / 8 with
-- NQ = ceil(NX / 8)), so one read returns eight neighbouring blocks of a row:
-- rd_data(j) = block (rd_x + j, rd_y) of level rd_lvl, two clk cycles after
-- rd_lvl / rd_y / rd_x (rd_x may be negative; blocks outside the level are
-- undefined). There is no frame synchronisation: a reader may see blocks of
-- two consecutive frames.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.cam_search_pkg.all;

entity d5m_levels is
    port(
        pixclk  : in  std_logic;
        q_we    : in  std_logic;
        q_x     : in  unsigned(8 downto 0);    -- 0 .. 319
        q_y     : in  unsigned(7 downto 0);    -- 0 .. 239
        q_val   : in  unsigned(9 downto 0);

        clk     : in  std_logic;
        rd_lvl  : in  natural range 0 to 4;
        rd_y    : in  natural range 0 to 255;
        rd_x    : in  integer range -16 to 511;
        rd_data : out lv8_t
    );
end entity d5m_levels;

architecture rtl of d5m_levels is
    -- the few multipliers here in logic: nn_core needs every DSP block of its clock region
    attribute multstyle : string;
    attribute multstyle of rtl : architecture is "logic";
    type lv_t is array (0 to 4) of natural;
    constant KQ : lv_t := (12, 8, 4, 2, 1);    -- quads per block side, levels 0..4
    constant NX : lv_t := (26, 40, 80, 160, 320);
    constant NY : lv_t := (20, 30, 60, 120, 240);

    type q_t is array (0 to 4) of lv8_t;       -- per level: banks 0..7
    signal q_lvl   : q_t := (others => (others => (others => '0')));
    signal lvl_d   : natural range 0 to 4 := 0;
    signal rot_d   : natural range 0 to 7 := 0;
    signal rd_r    : lv8_t := (others => (others => '0'));

    -- block column c of the eight read from rd_x that lies in bank k
    function col_of(x : integer; k : natural) return integer is
    begin
        return x + ((k - x) mod 8);
    end function;
begin
    -- level 4: the quads themselves
    gen_l4 : block
        constant NQ : natural := 40;
        type ram_t is array (0 to NQ * 240 - 1) of unsigned(9 downto 0);
        signal w_we : std_logic := '0';
        signal w_k  : natural range 0 to 7 := 0;
        signal w_a  : natural range 0 to NQ * 240 - 1 := 0;
        signal w_d  : unsigned(9 downto 0) := (others => '0');
    begin
        l4_w : process(pixclk)
        begin
            if rising_edge(pixclk) then
                w_we <= q_we;
                w_k  <= to_integer(q_x(2 downto 0));
                w_a  <= to_integer(q_y) * NQ + to_integer(q_x(8 downto 3));
                w_d  <= q_val;
            end if;
        end process;
        gen_b : for k in 0 to 7 generate
            signal ram : ram_t;         -- one signal per bank (an array of banks was sized to 2^n)
        begin
            l4_wb : process(pixclk)
            begin
                if rising_edge(pixclk) then
                    if w_we = '1' and w_k = k then
                        ram(w_a) <= w_d;
                    end if;
                end if;
            end process;
            -- the address is clamped into the RAM's range (blocks outside are undefined):
            -- with a merely guarded integer address Quartus sized the RAM to the next power of two
            l4_rb : process(clk)
                variable c, t : integer;
                variable a    : natural range 0 to NQ * 240 - 1;
            begin
                if rising_edge(clk) then
                    c := col_of(rd_x, k);
                    t := rd_y * NQ + c / 8;
                    if c >= 0 and t < NQ * 240 then a := t; else a := 0; end if;
                    q_lvl(4)(k) <= ram(a);
                end if;
            end process;
        end generate;
    end block;

    gen_lv : for L in 0 to 3 generate
        constant KL  : natural := KQ(L);
        constant NXL : natural := NX(L);
        constant NYL : natural := NY(L);
        constant NQ  : natural := (NXL + 7) / 8;
        constant AW  : natural := 18;          -- 144 * 1023 < 2^18
        type col_t is array (0 to NXL - 1) of unsigned(AW - 1 downto 0);
        type lv_ram_t is array (0 to NQ * NYL - 1) of unsigned(9 downto 0);
        signal col     : col_t;
        signal col_q   : unsigned(AW - 1 downto 0) := (others => '0');
        signal h       : unsigned(AW - 1 downto 0) := (others => '0');
        signal gx      : natural range 0 to KL - 1 := 0;  -- quad within the block, x
        signal bx      : natural range 0 to 511 := 0;
        signal gy      : natural range 0 to KL - 1 := 0;
        signal by      : natural range 0 to 255 := 0;
        signal p_go    : std_logic := '0';
        signal p_bx    : natural range 0 to NXL - 1 := 0;
        signal p_by    : natural range 0 to NYL - 1 := 0;
        signal p_h     : unsigned(AW - 1 downto 0) := (others => '0');
        signal p_first : boolean := true;
        signal p_last  : boolean := false;
        signal r_we    : std_logic := '0';
        signal r_k     : natural range 0 to 7 := 0;
        signal r_wa    : natural range 0 to NQ * NYL - 1 := 0;
        signal r_wd    : unsigned(9 downto 0) := (others => '0');

        function norm(s : unsigned(AW - 1 downto 0)) return unsigned is
            variable p : unsigned(AW + 9 - 1 downto 0);
        begin
            case KL is
                when 12     => p := s * to_unsigned(455, 9);
                               return p(25 downto 16);
                when 8      => return s(15 downto 6);
                when 4      => return s(13 downto 4);
                when others => return s(11 downto 2);
            end case;
        end function;
    begin
        acc : process(pixclk)
            variable hs  : unsigned(AW - 1 downto 0);
            variable sum : unsigned(AW - 1 downto 0);
        begin
            if rising_edge(pixclk) then
                p_go <= '0';
                r_we <= '0';
                if q_we = '1' then
                    -- horizontal: h sums the quads of the current block in this row
                    if q_x = 0 then
                        hs := resize(q_val, AW);
                        gx <= 1;                      -- KL >= 2
                        bx <= 0;
                    else
                        if gx = 0 then
                            hs := resize(q_val, AW);
                        else
                            hs := h + q_val;
                        end if;
                        if gx = KL - 1 then
                            gx <= 0;
                            bx <= bx + 1;
                            if bx < NXL and by < NYL then   -- last quad of a block: column update
                                p_go    <= '1';
                                p_bx    <= bx;
                                p_by    <= by;
                                p_h     <= hs;
                                p_first <= gy = 0;
                                p_last  <= gy = KL - 1;
                            end if;
                        else
                            gx <= gx + 1;
                        end if;
                    end if;
                    h <= hs;
                    -- vertical: a frame starts at y = 0, a row ends at x = 319
                    if q_x = 0 and q_y = 0 then
                        gy <= 0;
                        by <= 0;
                    elsif q_x = 319 then
                        if gy = KL - 1 then
                            gy <= 0;
                            by <= by + 1;
                        else
                            gy <= gy + 1;
                        end if;
                    end if;
                end if;
                -- read-modify-write of the column accumulator (col_q was read with the quad)
                if p_go = '1' then
                    if p_first then
                        sum := p_h;
                    else
                        sum := col_q + p_h;
                    end if;
                    if p_last then
                        r_we <= '1';
                        r_k  <= p_bx mod 8;
                        r_wa <= p_by * NQ + p_bx / 8;
                        r_wd <= norm(sum);
                    else
                        col(p_bx) <= sum;
                    end if;
                end if;
            end if;
        end process;

        -- column accumulator read port: the block column of the quad being added
        col_rd : process(pixclk)
        begin
            if rising_edge(pixclk) then
                if q_we = '1' and bx < NXL then
                    col_q <= col(bx);
                end if;
            end if;
        end process;

        gen_b : for k in 0 to 7 generate
            signal ram : lv_ram_t;
        begin
            lv_wb : process(pixclk)
            begin
                if rising_edge(pixclk) then
                    if r_we = '1' and r_k = k then
                        ram(r_wa) <= r_wd;
                    end if;
                end if;
            end process;
            lv_rb : process(clk)
                variable c, t : integer;
                variable a    : natural range 0 to NQ * NYL - 1;
            begin
                if rising_edge(clk) then
                    c := col_of(rd_x, k);
                    t := rd_y * NQ + c / 8;
                    if c >= 0 and t < NQ * NYL then a := t; else a := 0; end if;
                    q_lvl(L)(k) <= ram(a);
                end if;
            end process;
        end generate;
    end generate;

    -- level and rotation: rd_data(j) = bank (rd_x + j) mod 8
    rd_mux : process(clk)
    begin
        if rising_edge(clk) then
            lvl_d <= rd_lvl;
            rot_d <= rd_x mod 8;
            for j in 0 to 7 loop
                rd_r(j) <= q_lvl(lvl_d)((rot_d + j) mod 8);
            end loop;
        end if;
    end process;
    rd_data <= rd_r;
end architecture rtl;
