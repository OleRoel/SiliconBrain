-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Measures the D5M video timing in the PIXCLK domain and hands the results of
-- each finished frame to the system clock domain.
--   lines      LVAL pulses in the last frame          (expect 480)
--   pixels     PIXCLK cycles with LVAL = 1, last line (expect 640)
--   center_pix raw 12-bit value at line CENTER_LINE (1-based), column
--              CENTER_COL (0-based, must be > 0)
--   frame_cnt  frames seen (wraps)
-- Inputs are captured on the falling PIXCLK edge like the Terasic demos.
--
-- CDC: the hold registers change only at the end of a frame (FVAL falling) and
-- then toggle frame_tgl. The system side synchronises frame_tgl and copies the
-- hold registers one synchroniser delay later, while they are stable for a
-- whole frame. The SDC treats the clocks as asynchronous.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity d5m_frame_stats is
    generic(
        CENTER_LINE : natural := 240;
        CENTER_COL  : natural := 320
    );
    port(
        pixclk      : in  std_logic;
        fval        : in  std_logic;
        lval        : in  std_logic;
        data        : in  std_logic_vector(11 downto 0);

        clk         : in  std_logic;
        rst         : in  std_logic;   -- clk domain
        lines       : out unsigned(15 downto 0);
        pixels      : out unsigned(15 downto 0);
        center_pix  : out std_logic_vector(11 downto 0);
        frame_cnt   : out unsigned(15 downto 0);
        frame_pulse : out std_logic;   -- clk domain, one cycle per frame
        fval_live   : out std_logic;   -- synchronised FVAL
        pix_alive   : out std_logic    -- PIXCLK divided by 2^24
    );
end entity d5m_frame_stats;

architecture rtl of d5m_frame_stats is
    -- PIXCLK domain
    signal fv_n, lv_n   : std_logic := '0';
    signal d_n          : std_logic_vector(11 downto 0) := (others => '0');
    signal fv, lv       : std_logic := '0';
    signal fv_d, lv_d   : std_logic := '0';
    signal d_r          : std_logic_vector(11 downto 0) := (others => '0');
    signal line_cnt     : unsigned(15 downto 0) := (others => '0');
    signal pix_cnt      : unsigned(15 downto 0) := (others => '0');
    signal last_pix     : unsigned(15 downto 0) := (others => '0');
    signal center_r     : std_logic_vector(11 downto 0) := (others => '0');
    signal hold_lines   : unsigned(15 downto 0) := (others => '0');
    signal hold_pix     : unsigned(15 downto 0) := (others => '0');
    signal hold_center  : std_logic_vector(11 downto 0) := (others => '0');
    signal frame_tgl    : std_logic := '0';
    signal heartbeat    : unsigned(23 downto 0) := (others => '0');

    -- clk domain
    signal tgl_s        : std_logic_vector(2 downto 0) := (others => '0');
    signal fv_s, hb_s   : std_logic_vector(1 downto 0) := (others => '0');
    signal lines_r      : unsigned(15 downto 0) := (others => '0');
    signal pixels_r     : unsigned(15 downto 0) := (others => '0');
    signal center_o     : std_logic_vector(11 downto 0) := (others => '0');
    signal frames_r     : unsigned(15 downto 0) := (others => '0');
    signal pulse_r      : std_logic := '0';
begin
    capture : process(pixclk)
    begin
        if falling_edge(pixclk) then
            fv_n <= fval;
            lv_n <= lval;
            d_n  <= data;
        end if;
    end process;

    measure : process(pixclk)
    begin
        if rising_edge(pixclk) then
            fv   <= fv_n;
            lv   <= lv_n;
            d_r  <= d_n;
            fv_d <= fv;
            lv_d <= lv;
            heartbeat <= heartbeat + 1;

            if fv = '1' and fv_d = '0' then
                line_cnt <= (others => '0');
            elsif fv = '1' and lv = '1' and lv_d = '0' then
                line_cnt <= line_cnt + 1;
            end if;

            if lv = '1' then
                pix_cnt <= pix_cnt + 1;
                if line_cnt = CENTER_LINE and pix_cnt = CENTER_COL then
                    center_r <= d_r;
                end if;
            elsif lv_d = '1' then
                last_pix <= pix_cnt;
                pix_cnt  <= (others => '0');
            end if;

            if fv = '0' and fv_d = '1' then
                hold_lines  <= line_cnt;
                hold_pix    <= last_pix;
                hold_center <= center_r;
                frame_tgl   <= not frame_tgl;
            end if;
        end if;
    end process;

    sync : process(clk)
    begin
        if rising_edge(clk) then
            tgl_s   <= tgl_s(1 downto 0) & frame_tgl;
            fv_s    <= fv_s(0) & fv;
            hb_s    <= hb_s(0) & heartbeat(heartbeat'high);
            pulse_r <= '0';
            if rst = '1' then
                lines_r  <= (others => '0');
                pixels_r <= (others => '0');
                center_o <= (others => '0');
                frames_r <= (others => '0');
            elsif tgl_s(2) /= tgl_s(1) then
                lines_r  <= hold_lines;
                pixels_r <= hold_pix;
                center_o <= hold_center;
                frames_r <= frames_r + 1;
                pulse_r  <= '1';
            end if;
        end if;
    end process;

    lines       <= lines_r;
    pixels      <= pixels_r;
    center_pix  <= center_o;
    frame_cnt   <= frames_r;
    frame_pulse <= pulse_r;
    fval_live   <= fv_s(1);
    pix_alive   <= hb_s(1);
end architecture rtl;
