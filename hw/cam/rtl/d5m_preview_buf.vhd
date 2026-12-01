-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- HDMI preview, frame buffer: each 2x2 quad of the camera's Bayer stream
-- (one R, two G, one B sample, whatever the mirroring) becomes one gray
-- pixel, so a PIXELS x LINES frame is stored as (PIXELS/2) x (LINES/2) words
-- of (R + G + G + B) / 16 (10 bit) without demosaicing. Default 640x480 ->
-- 320x240 = 76,800 words in M20K blocks.
--
-- PIXCLK domain (inputs captured on the falling edge, like d5m_frame_stats):
-- even lines store the column-pair sums in a line buffer, odd lines add their
-- own column-pair sums and write the quad. Lines and pixels beyond
-- PIXELS x LINES are ignored, and nothing is written until FVAL has risen
-- once (no frame joined halfway).
-- Read side (rd_clk, the video clock): rd_data = word rd_addr = y * PIXELS/2 + x,
-- one clock after rd_addr. There is no frame synchronisation: the video side
-- may show the top of one camera frame and the bottom of the previous one.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity d5m_preview_buf is
    generic(
        PIXELS : positive := 640;   -- even
        LINES  : positive := 480    -- even
    );
    port(
        pixclk  : in  std_logic;
        fval    : in  std_logic;
        lval    : in  std_logic;
        data    : in  std_logic_vector(11 downto 0);

        rd_clk  : in  std_logic;
        rd_addr : in  unsigned(16 downto 0);
        rd_data : out unsigned(9 downto 0)
    );
end entity d5m_preview_buf;

architecture rtl of d5m_preview_buf is
    constant W     : positive := PIXELS / 2;
    constant H     : positive := LINES / 2;
    constant DEPTH : positive := W * H;

    type fb_t is array (0 to DEPTH - 1) of std_logic_vector(9 downto 0);
    type lb_t is array (0 to W - 1) of unsigned(12 downto 0);

    signal fb      : fb_t;
    signal lb      : lb_t;

    signal fv_n, lv_n : std_logic := '0';
    signal d_n        : std_logic_vector(11 downto 0) := (others => '0');
    signal fv, lv     : std_logic := '0';
    signal fv_d       : std_logic := '1';   -- '1': no rising edge if FVAL is high at start
    signal lv_d       : std_logic := '0';
    signal d_r        : unsigned(11 downto 0) := (others => '0');
    signal col        : unsigned(11 downto 0) := (others => '0');
    signal row        : unsigned(11 downto 0) := (others => '0');
    signal framing    : std_logic := '0';
    signal p_even     : unsigned(11 downto 0) := (others => '0');

    signal lb_we      : std_logic := '0';
    signal lb_wa      : natural range 0 to W - 1 := 0;
    signal lb_wd      : unsigned(12 downto 0) := (others => '0');
    signal lb_ra      : natural range 0 to W - 1;
    signal lb_q       : unsigned(12 downto 0) := (others => '0');

    signal we         : std_logic := '0';
    signal wa         : natural range 0 to DEPTH - 1 := 0;
    signal wd         : std_logic_vector(9 downto 0) := (others => '0');
    signal rd_q       : std_logic_vector(9 downto 0) := (others => '0');
begin
    capture : process(pixclk)
    begin
        if falling_edge(pixclk) then
            fv_n <= fval;
            lv_n <= lval;
            d_n  <= data;
        end if;
    end process;

    quads : process(pixclk)
        variable pair : unsigned(12 downto 0);
        variable quad : unsigned(13 downto 0);
    begin
        if rising_edge(pixclk) then
            fv   <= fv_n;
            lv   <= lv_n;
            d_r  <= unsigned(d_n);
            fv_d <= fv;
            lv_d <= lv;

            -- Position of the current pixel (d_r, col, row)
            if lv = '1' then
                col <= col + 1;
            else
                col <= (others => '0');
            end if;
            if fv = '1' and fv_d = '0' then
                framing <= '1';
                row     <= (others => '0');
            elsif fv = '0' then
                framing <= '0';
            elsif lv = '0' and lv_d = '1' then
                row <= row + 1;
            end if;

            lb_we <= '0';
            we    <= '0';
            if fv = '1' and lv = '1' and framing = '1' and col < PIXELS and row < LINES then
                if col(0) = '0' then
                    p_even <= d_r;
                else
                    pair := ('0' & p_even) + d_r;
                    if row(0) = '0' then
                        lb_we <= '1';
                        lb_wa <= to_integer(col(11 downto 1));
                        lb_wd <= pair;
                    else
                        -- lb_q holds this column pair of the line above (read one cycle ago)
                        quad := ('0' & pair) + lb_q;
                        we <= '1';
                        wa <= to_integer(row(11 downto 1)) * W + to_integer(col(11 downto 1));
                        wd <= std_logic_vector(quad(13 downto 4));
                    end if;
                end if;
            end if;
        end if;
    end process;

    lb_ra <= to_integer(col(11 downto 1)) when col < PIXELS else 0;

    line_buf : process(pixclk)
    begin
        if rising_edge(pixclk) then
            if lb_we = '1' then
                lb(lb_wa) <= lb_wd;
            end if;
            lb_q <= lb(lb_ra);
        end if;
    end process;

    fb_wr : process(pixclk)
    begin
        if rising_edge(pixclk) then
            if we = '1' then
                fb(wa) <= wd;
            end if;
        end if;
    end process;

    fb_rd : process(rd_clk)
    begin
        if rising_edge(rd_clk) then
            if rd_addr < DEPTH then
                rd_q <= fb(to_integer(rd_addr));
            end if;
        end if;
    end process;

    rd_data <= unsigned(rd_q);
end architecture rtl;
