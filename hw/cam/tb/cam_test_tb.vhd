-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Self-checking testbench for d5m_i2c_config + d5m_frame_stats.
--   * behavioural MT9P001 I2C slave (mt9p001_i2c_model.vhd), pull-up on SDA
--   * small frame generator (NL lines x NP pixels) on a 25 MHz PIXCLK
--   * host requests (register write + read back) after the init sequence
-- Run: hw/cam/sim/run_sim.sh
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.mt9p001_model_pkg.all;

entity cam_test_tb is
end entity cam_test_tb;

architecture sim of cam_test_tb is
    constant CLK_PERIOD : time := 20 ns;   -- 50 MHz
    constant PIX_PERIOD : time := 40 ns;   -- 25 MHz
    constant NL         : natural := 6;
    constant NP         : natural := 10;
    constant HBLANK     : natural := 7;
    constant VBLANK     : natural := 25;
    constant N_FRAMES   : natural := 3;
    constant C_LINE     : natural := 3;    -- 1-based line number
    constant C_PIX      : natural := 4;    -- 0-based pixel index
    constant SHUTTER    : natural := 480;

    signal clk      : std_logic := '0';
    signal rst      : std_logic := '1';
    signal pixclk   : std_logic := '0';
    signal fval     : std_logic := '0';
    signal lval     : std_logic := '0';
    signal data     : std_logic_vector(11 downto 0) := (others => '0');

    signal scl      : std_logic;
    signal sda      : std_logic;
    signal sda_oe   : std_logic;
    signal regs     : regfile_t;

    signal cfg_done : std_logic;
    signal chip_id  : std_logic_vector(15 downto 0);
    signal nack_any : std_logic;

    signal req_valid : std_logic := '0';
    signal req_read  : std_logic := '0';
    signal req_reg   : std_logic_vector(7 downto 0) := (others => '0');
    signal req_wdata : std_logic_vector(15 downto 0) := (others => '0');
    signal req_ready : std_logic;
    signal req_rdata : std_logic_vector(15 downto 0);
    signal req_nack  : std_logic;

    signal lines, pixels, frame_cnt : unsigned(15 downto 0);
    signal center_pix : std_logic_vector(11 downto 0);
    signal frame_pulse, fval_live, pix_alive : std_logic;

    signal frames_done : boolean := false;
    signal sim_end     : boolean := false;

    function pix_value(line, pix : natural) return std_logic_vector is
    begin
        return std_logic_vector(to_unsigned(line * 16 + pix, 12));
    end function;
begin
    clk    <= not clk after CLK_PERIOD / 2 when not sim_end;
    pixclk <= not pixclk after PIX_PERIOD / 2 when not sim_end;

    -- I2C bus: pull-up, master (open drain), slave model (open drain)
    sda <= 'H';
    sda <= '0' when sda_oe = '1' else 'Z';

    i2c_model : entity work.mt9p001_i2c_model
        port map(scl => scl, sda => sda, regs => regs);

    dut_cfg : entity work.d5m_i2c_config
        generic map(CLK_HZ => 50_000_000, I2C_HZ => 1_000_000,
                    POWERUP_CYCLES => 1000, GAP_CYCLES => 50, SHUTTER => SHUTTER)
        port map(clk => clk, rst => rst, done => cfg_done, chip_id => chip_id,
                 nack_any => nack_any, scl_o => scl, sda_oe => sda_oe,
                 sda_i => to_x01(sda),
                 req_valid => req_valid, req_read => req_read, req_reg => req_reg,
                 req_wdata => req_wdata, req_ready => req_ready,
                 req_rdata => req_rdata, req_nack => req_nack);

    dut_stats : entity work.d5m_frame_stats
        generic map(CENTER_LINE => C_LINE, CENTER_COL => C_PIX)
        port map(pixclk => pixclk, fval => fval, lval => lval, data => data,
                 clk => clk, rst => rst, lines => lines, pixels => pixels,
                 center_pix => center_pix, frame_cnt => frame_cnt,
                 frame_pulse => frame_pulse, fval_live => fval_live,
                 pix_alive => pix_alive);

    -- Frame generator, outputs change on the rising PIXCLK edge
    frames : process
    begin
        wait for 1 us;
        for f in 1 to N_FRAMES loop
            wait until rising_edge(pixclk);
            fval <= '1';
            for i in 1 to HBLANK loop wait until rising_edge(pixclk); end loop;
            for l in 1 to NL loop
                for p in 0 to NP - 1 loop
                    lval <= '1';
                    data <= pix_value(l, p);
                    wait until rising_edge(pixclk);
                end loop;
                lval <= '0';
                data <= (others => '0');
                for i in 1 to HBLANK loop wait until rising_edge(pixclk); end loop;
            end loop;
            fval <= '0';
            for i in 1 to VBLANK loop wait until rising_edge(pixclk); end loop;
        end loop;
        frames_done <= true;
        wait;
    end process;

    check : process
        variable errors : natural := 0;
        procedure expect(cond : boolean; msg : string) is
        begin
            if not cond then
                report "FAIL: " & msg severity error;
                errors := errors + 1;
            end if;
        end procedure;
        -- One host request; waits until it has finished.
        procedure host(rd : std_logic; reg : std_logic_vector(7 downto 0);
                       val : std_logic_vector(15 downto 0)) is
        begin
            wait until rising_edge(clk) and req_ready = '1' for 1 ms;
            req_valid <= '1';
            req_read  <= rd;
            req_reg   <= reg;
            req_wdata <= val;
            wait until rising_edge(clk);
            req_valid <= '0';
            wait until rising_edge(clk) and req_ready = '1' for 1 ms;
            expect(req_ready = '1', "host request did not finish");
        end procedure;
    begin
        wait for 5 * CLK_PERIOD;
        rst <= '0';

        wait until cfg_done = '1' for 2 ms;
        expect(cfg_done = '1', "I2C sequence did not finish");
        expect(chip_id = x"1801", "chip ID read back as 0x" & to_hstring(chip_id));
        expect(nack_any = '0', "unexpected NACK");
        expect(regs(16#03#) = x"077F", "ROW_SIZE = 0x" & to_hstring(regs(16#03#)));
        expect(regs(16#04#) = x"09FF", "COLUMN_SIZE = 0x" & to_hstring(regs(16#04#)));
        expect(regs(16#22#) = x"0033", "ROW_ADDRESS_MODE = 0x" & to_hstring(regs(16#22#)));
        expect(regs(16#23#) = x"0033", "COLUMN_ADDRESS_MODE = 0x" & to_hstring(regs(16#23#)));
        expect(regs(16#09#) = std_logic_vector(to_unsigned(SHUTTER, 16)),
               "SHUTTER_WIDTH_LOWER = 0x" & to_hstring(regs(16#09#)));
        expect(regs(16#10#) = x"0000", "PLL_CONTROL written with the PLL off");
        expect(regs(16#20#) = x"0040", "READ_MODE_2 = 0x" & to_hstring(regs(16#20#)));

        -- Host access: write a gain register, read it and CHIP_VERSION back
        host('0', x"35", x"0018");
        expect(regs(16#35#) = x"0018", "host write: reg 0x35 = 0x" & to_hstring(regs(16#35#)));
        expect(req_nack = '0', "host write NACK");
        host('1', x"35", x"0000");
        expect(req_rdata = x"0018", "host read: reg 0x35 = 0x" & to_hstring(req_rdata));
        host('1', x"00", x"0000");
        expect(req_rdata = x"1801", "host read: reg 0x00 = 0x" & to_hstring(req_rdata));
        expect(cfg_done = '1' and nack_any = '0', "done/NACK after host requests");

        if not frames_done then
            wait until frames_done;
        end if;
        wait for 1 us;
        expect(frame_cnt = N_FRAMES, "frame_cnt = " & integer'image(to_integer(frame_cnt)));
        expect(lines = NL, "lines = " & integer'image(to_integer(lines)));
        expect(pixels = NP, "pixels = " & integer'image(to_integer(pixels)));
        expect(center_pix = pix_value(C_LINE, C_PIX),
               "center_pix = 0x" & to_hstring(center_pix));

        if errors = 0 then
            report "PASS: cam_test_tb (I2C config + host requests + frame stats)" severity note;
        else
            report "cam_test_tb: " & integer'image(errors) & " check(s) failed" severity error;
        end if;
        sim_end <= true;
        wait;
    end process;
end architecture sim;
