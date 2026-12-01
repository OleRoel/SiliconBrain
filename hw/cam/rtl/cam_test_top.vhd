-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Standalone TRDB-D5M bring-up for the DE25-Nano (no HPS). Camera on GPIO1.
--
-- KEY[0]  reset (press to restart sensor reset + I2C sequence)
-- SW[3:1] LED page, SW[0] byte select (0 = low byte, 1 = high byte)
--   0 status      b0 I2C done      b1 chip ID = 0x1801  b2 NACK seen
--                 b3 frames (blink) b4 PIXCLK alive     b5 CLOCK1_50 alive
--                 b6 640x480 seen   b7 FVAL live
--   1 chip ID   2 lines/frame   3 pixels/line   4 frames per second
--   5 centre pixel (12-bit raw)  6 frame counter  7 constant 0xA55A (LED check)
-- LEDs are active low on this board.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity cam_test_top is
    port(
        CLOCK1_50   : in    std_logic;
        KEY         : in    std_logic_vector(1 downto 0);
        SW          : in    std_logic_vector(3 downto 0);
        LEDR        : out   std_logic_vector(7 downto 0);

        D5M_PIXCLK  : in    std_logic;
        D5M_D       : in    std_logic_vector(11 downto 0);
        D5M_FVAL    : in    std_logic;
        D5M_LVAL    : in    std_logic;
        D5M_STROBE  : in    std_logic;
        D5M_XCLKIN  : out   std_logic;
        D5M_RESET_N : out   std_logic;
        D5M_TRIGGER : out   std_logic;
        D5M_SCLK    : out   std_logic;
        D5M_SDATA   : inout std_logic
    );
end entity cam_test_top;

architecture rtl of cam_test_top is
    constant CLK_HZ : positive := 50_000_000;

    -- Agilex 5 Reset Release IP (hw/cam/syn/ip/reset_release.ip): '1' until the
    -- whole fabric has left configuration.
    component reset_release is
        port(ninit_done : out std_logic);
    end component;

    signal ninit_done  : std_logic;
    signal clk         : std_logic;
    signal rst_s       : std_logic_vector(2 downto 0) := (others => '1');
    signal rst         : std_logic;
    signal xclk        : std_logic := '0';
    signal sens_rst_n  : std_logic := '0';
    signal sens_cnt    : natural range 0 to CLK_HZ / 1000 := 0;   -- 1 ms
    signal cfg_rst     : std_logic;

    signal cfg_done    : std_logic;
    signal chip_id     : std_logic_vector(15 downto 0);
    signal nack_any    : std_logic;
    signal scl         : std_logic;
    signal sda_oe      : std_logic;

    signal lines       : unsigned(15 downto 0);
    signal pixels      : unsigned(15 downto 0);
    signal center_pix  : std_logic_vector(11 downto 0);
    signal frame_cnt   : unsigned(15 downto 0);
    signal frame_pulse : std_logic;
    signal fval_live   : std_logic;
    signal pix_alive   : std_logic;

    signal sec_cnt     : natural range 0 to CLK_HZ - 1 := 0;
    signal fps_cnt     : unsigned(15 downto 0) := (others => '0');
    signal fps         : unsigned(15 downto 0) := (others => '0');
    signal clk_hb      : unsigned(25 downto 0) := (others => '0');
    signal sw_s0, sw_s : std_logic_vector(3 downto 0) := (others => '0');
    signal page        : std_logic_vector(15 downto 0);
    signal status      : std_logic_vector(7 downto 0);
    signal leds        : std_logic_vector(7 downto 0) := (others => '0');
begin
    clk <= CLOCK1_50;

    rr : reset_release
        port map(ninit_done => ninit_done);

    reset_sync : process(clk)
    begin
        if rising_edge(clk) then
            rst_s <= rst_s(1 downto 0) & (ninit_done or not KEY(0));
        end if;
    end process;
    rst <= rst_s(2);

    -- 25 MHz EXTCLK for the sensor, plus a 1 ms sensor reset after KEY[0].
    sensor_clk_rst : process(clk)
    begin
        if rising_edge(clk) then
            xclk <= not xclk;
            if rst = '1' then
                sens_rst_n <= '0';
                sens_cnt   <= 0;
            elsif sens_cnt /= CLK_HZ / 1000 then
                sens_cnt <= sens_cnt + 1;
            else
                sens_rst_n <= '1';
            end if;
        end if;
    end process;

    D5M_XCLKIN  <= xclk;
    D5M_RESET_N <= sens_rst_n;
    D5M_TRIGGER <= '1';
    cfg_rst     <= not sens_rst_n;

    i2c_cfg : entity work.d5m_i2c_config
        generic map(CLK_HZ => CLK_HZ, I2C_HZ => 100_000)
        port map(
            clk => clk, rst => cfg_rst,
            done => cfg_done, chip_id => chip_id, nack_any => nack_any,
            scl_o => scl, sda_oe => sda_oe, sda_i => D5M_SDATA
        );

    D5M_SCLK  <= scl;
    D5M_SDATA <= '0' when sda_oe = '1' else 'Z';

    stats : entity work.d5m_frame_stats
        port map(
            pixclk => D5M_PIXCLK, fval => D5M_FVAL, lval => D5M_LVAL, data => D5M_D,
            clk => clk, rst => rst,
            lines => lines, pixels => pixels, center_pix => center_pix,
            frame_cnt => frame_cnt, frame_pulse => frame_pulse,
            fval_live => fval_live, pix_alive => pix_alive
        );

    fps_meter : process(clk)
    begin
        if rising_edge(clk) then
            clk_hb <= clk_hb + 1;
            if sec_cnt = CLK_HZ - 1 then
                sec_cnt <= 0;
                fps     <= fps_cnt;
                fps_cnt <= (others => '0');
                if frame_pulse = '1' then
                    fps_cnt <= to_unsigned(1, fps_cnt'length);
                end if;
            else
                sec_cnt <= sec_cnt + 1;
                if frame_pulse = '1' then
                    fps_cnt <= fps_cnt + 1;
                end if;
            end if;
        end if;
    end process;

    status <= fval_live
            & ((lines ?= 480) and (pixels ?= 640))
            & clk_hb(clk_hb'high)
            & pix_alive
            & frame_cnt(2)
            & nack_any
            & (chip_id ?= x"1801")
            & cfg_done;

    with sw_s(3 downto 1) select page <=
        x"00" & status                    when "000",
        chip_id                           when "001",
        std_logic_vector(lines)           when "010",
        std_logic_vector(pixels)          when "011",
        std_logic_vector(fps)             when "100",
        x"0" & center_pix                 when "101",
        std_logic_vector(frame_cnt)       when "110",
        x"A55A"                           when others;

    led_out : process(clk)
    begin
        if rising_edge(clk) then
            sw_s0 <= SW;
            sw_s  <= sw_s0;
            if sw_s(0) = '1' then
                leds <= page(15 downto 8);
            else
                leds <= page(7 downto 0);
            end if;
        end if;
    end process;

    LEDR <= not leds;
end architecture rtl;
