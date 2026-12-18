-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- TRDB-D5M (MT9P001) configuration over I2C. After reset:
--   1. wait POWERUP_CYCLES (sensor reset + EXTCLK settling),
--   2. read CHIP_VERSION (reg 0x00, expected 0x1801) with a repeated START,
--   3. write the CFG register list (16-bit values, MSB first),
-- then 'done' stays '1' and host requests are executed: one register read or
-- write each, accepted while 'req_ready' = '1' (the bring-up design leaves
-- the request port unconnected).
-- Register values follow the Terasic DE2-115 / sahandKashani TRDB_D5M demos:
-- 2560x1920 window with 4x skip -> 640x480 output (ROW_MODE: 0x0033 = rows
-- binned 4x as in the demos, 0x0013 = binned 2x, 0x0003 = only skipped;
-- columns always bin 4x + skip 4x). SHUTTER is the exposure in
-- rows (Shutter Width Lower), GAIN the global gain (reg 0x35, 8 = 1x).
-- PLL_M = 0: sensor PLL unused, PIXCLK = XCLKIN. Else PIXCLK = XCLKIN / PLL_N
-- * PLL_M / PLL_P1, with XCLKIN / PLL_N in 2 .. 13.5 MHz and the VCO (XCLKIN /
-- PLL_N * PLL_M) in 180 .. 360 MHz: the PLL is powered and set first and used
-- after the last register, so it has the 7 writes between (I2C_HZ 100 kHz:
-- ~2.7 ms) to lock (1 ms).
-- Frame timing (MT9P001 data sheet, horizontal blank 0, vertical blank 25):
--   t_row = 2 * max(320 + HBmin, 486 + 346 * row_bin) PIXCLKs,
--   HBmin = 346 * (row_bin + 1) + 64 + 10 (columns binned 4x),
--   frame = max(480 + 26, SHUTTER + 1) rows.
-- At 25 MHz: rows binned 4x 142.2 us per row, 72 ms per frame (13.9 fps);
-- binned 2x 86.9 us, 44 ms (22.7 fps); only skipped 59.2 us, 30 ms (33.4 fps)
-- (all measured on the board 2026-11-23); binned 2x at 37.5 MHz 57.9 us, 29 ms
-- (34 fps), at 50 MHz 43.4 us, 22 ms (45 fps; both measured 2026-12-17), at 75 MHz
-- 29.0 us, 15 ms (68 fps; measured 2026-12-18).
-- A shorter row collects less light
-- at the same SHUTTER, so GAIN makes up for it: 0x0D (1.625x) at bin 2x
-- (0x11, 2.125x, at 75 MHz),
-- 0x13 (2.375x) without binning. Without binning, thin strokes of small
-- digits alias between the read rows (iPad, 1000 MNIST images: 93.5 % vs.
-- 95.4 %); 2x binning keeps them (165 smallest images: 97.0 % vs. 95.2 %).
-- READ_MODE_2 (reg 0x20): 0x0040 is the sensor default; 0xC040 mirrors rows
-- and columns (a 180 degree turn, as in the Terasic demos) and keeps Row BLC.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity d5m_i2c_config is
    generic(
        CLK_HZ         : positive := 50_000_000;
        I2C_HZ         : positive := 100_000;
        POWERUP_CYCLES : positive := 2_500_000;   -- 50 ms at 50 MHz
        GAP_CYCLES     : positive := 500;
        SHUTTER        : natural  := 1943;        -- sensor default (~5 fps)
        READ_MODE_2    : natural  := 16#0040#;    -- sensor default (no mirroring)
        ROW_MODE       : natural  := 16#0033#;    -- reg 0x22: rows bin 4x + skip 4x
        GAIN           : natural  := 16#0008#;    -- reg 0x35: 1x (sensor default)
        PLL_M          : natural  := 0;           -- reg 0x11 [15:8], 16 .. 255; 0 = PLL off
        PLL_N          : positive := 1;           -- reg 0x11 [5:0] + 1
        PLL_P1         : positive := 1            -- reg 0x12 [4:0] + 1
    );
    port(
        clk       : in  std_logic;
        rst       : in  std_logic;
        done      : out std_logic;
        chip_id   : out std_logic_vector(15 downto 0);
        nack_any  : out std_logic;
        scl_o     : out std_logic;
        sda_oe    : out std_logic;
        sda_i     : in  std_logic;
        -- Host access after the init sequence
        req_valid : in  std_logic := '0';
        req_read  : in  std_logic := '0';                  -- '1' read, '0' write
        req_reg   : in  std_logic_vector(7 downto 0)  := (others => '0');
        req_wdata : in  std_logic_vector(15 downto 0) := (others => '0');
        req_ready : out std_logic;                         -- idle, req_valid is taken now
        req_rdata : out std_logic_vector(15 downto 0);     -- result of the last host read
        req_nack  : out std_logic                          -- NACK in the last host request
    );
end entity d5m_i2c_config;

architecture rtl of d5m_i2c_config is
    constant DEV_WR : std_logic_vector(7 downto 0) := x"BA";
    constant DEV_RD : std_logic_vector(7 downto 0) := x"BB";

    constant CMD_START : std_logic_vector(1 downto 0) := "00";
    constant CMD_STOP  : std_logic_vector(1 downto 0) := "01";
    constant CMD_TX    : std_logic_vector(1 downto 0) := "10";
    constant CMD_RX    : std_logic_vector(1 downto 0) := "11";

    type reg_write_t is record
        reg : std_logic_vector(7 downto 0);
        val : std_logic_vector(15 downto 0);
    end record;
    type reg_list_t is array (natural range <>) of reg_write_t;

    constant CFG_SENSOR : reg_list_t := (
        (x"03", x"077F"),   -- ROW_SIZE      1919 -> 1920 rows
        (x"04", x"09FF"),   -- COLUMN_SIZE   2559 -> 2560 columns
        (x"22", std_logic_vector(to_unsigned(ROW_MODE, 16))),      -- ROW_ADDRESS_MODE
        (x"23", x"0033"),   -- COLUMN_ADDRESS_MODE bin 4x, skip 4x
        (x"20", std_logic_vector(to_unsigned(READ_MODE_2, 16))),   -- READ_MODE_2
        (x"09", std_logic_vector(to_unsigned(SHUTTER, 16))),       -- SHUTTER_WIDTH_LOWER
        (x"35", std_logic_vector(to_unsigned(GAIN, 16)))           -- GLOBAL_GAIN
    );
    constant CFG_PLL : reg_list_t := (
        (x"10", x"0051"),   -- PLL_CONTROL   power up, not used yet
        (x"11", std_logic_vector(to_unsigned(PLL_M * 256 + PLL_N - 1, 16))),   -- PLL_CONFIG_1
        (x"12", std_logic_vector(to_unsigned(PLL_P1 - 1, 16)))     -- PLL_CONFIG_2
    );
    constant CFG_PLL_USE : reg_list_t(0 to 0) := (0 => (x"10", x"0053"));   -- PLL_CONTROL: use it

    function cfg_list return reg_list_t is
    begin
        if PLL_M = 0 then
            return CFG_SENSOR;
        end if;
        return CFG_PLL & CFG_SENSOR & CFG_PLL_USE;
    end function;

    constant CFG_ALL : reg_list_t := cfg_list;
    constant CFG     : reg_list_t(0 to CFG_ALL'length - 1) := CFG_ALL;

    -- Transaction 0 reads CHIP_VERSION; transactions 1..CFG'length write CFG.
    constant LAST_TXN  : natural := CFG'length;
    constant RD_STEPS  : natural := 8;   -- START BA reg START BB RX RX STOP
    constant WR_STEPS  : natural := 6;   -- START BA reg hi lo STOP

    type state_t is (S_POWERUP, S_ISSUE, S_BUSY, S_GAP, S_IDLE);
    signal state : state_t := S_POWERUP;
    signal txn   : natural range 0 to LAST_TXN := 0;
    signal step  : natural range 0 to RD_STEPS - 1 := 0;
    signal wait_cnt : natural range 0 to POWERUP_CYCLES := 0;

    signal e_valid : std_logic := '0';
    signal e_cmd   : std_logic_vector(1 downto 0) := CMD_START;
    signal e_tx    : std_logic_vector(7 downto 0) := (others => '0');
    signal e_ack   : std_logic := '0';
    signal e_done  : std_logic;
    signal e_rx    : std_logic_vector(7 downto 0);
    signal e_nack  : std_logic;

    signal id_reg    : std_logic_vector(15 downto 0) := (others => '0');
    signal nack_r    : std_logic := '0';
    signal init_done : std_logic := '0';

    -- Current host request (host = '1' while it runs)
    signal host    : std_logic := '0';
    signal h_read  : std_logic := '0';
    signal h_reg   : std_logic_vector(7 downto 0)  := (others => '0');
    signal h_val   : std_logic_vector(15 downto 0) := (others => '0');
    signal h_rdata : std_logic_vector(15 downto 0) := (others => '0');
    signal h_nack  : std_logic := '0';
begin
    done      <= init_done;
    chip_id   <= id_reg;
    nack_any  <= nack_r;
    req_ready <= '1' when state = S_IDLE else '0';
    req_rdata <= h_rdata;
    req_nack  <= h_nack;

    engine : entity work.i2c_byte_engine
        generic map(CLK_HZ => CLK_HZ, I2C_HZ => I2C_HZ)
        port map(
            clk => clk, rst => rst,
            cmd_valid => e_valid, cmd => e_cmd, tx_byte => e_tx, rx_ack => e_ack,
            done => e_done, rx_byte => e_rx, nack => e_nack,
            scl_o => scl_o, sda_oe => sda_oe, sda_i => sda_i
        );

    process(clk)
        variable is_read   : boolean;
        variable t_reg     : std_logic_vector(7 downto 0);
        variable t_val     : std_logic_vector(15 downto 0);
        variable last_step : natural;
    begin
        if rising_edge(clk) then
            e_valid <= '0';

            if rst = '1' then
                state     <= S_POWERUP;
                txn       <= 0;
                step      <= 0;
                wait_cnt  <= 0;
                id_reg    <= (others => '0');
                nack_r    <= '0';
                init_done <= '0';
                host      <= '0';
                h_rdata   <= (others => '0');
                h_nack    <= '0';
            else
                -- Transaction being executed: host request, CHIP_VERSION read or CFG write
                if host = '1' then
                    is_read := h_read = '1';
                    t_reg   := h_reg;
                    t_val   := h_val;
                elsif txn = 0 then
                    is_read := true;
                    t_reg   := x"00";
                    t_val   := (others => '0');
                else
                    is_read := false;
                    t_reg   := CFG(txn - 1).reg;
                    t_val   := CFG(txn - 1).val;
                end if;
                if is_read then
                    last_step := RD_STEPS - 1;
                else
                    last_step := WR_STEPS - 1;
                end if;

                case state is
                    when S_POWERUP =>
                        if wait_cnt = POWERUP_CYCLES then
                            state <= S_ISSUE;
                        else
                            wait_cnt <= wait_cnt + 1;
                        end if;

                    when S_ISSUE =>
                        e_valid <= '1';
                        e_ack   <= '0';
                        e_tx    <= (others => '0');
                        if is_read then
                            case step is
                                when 0 | 3  => e_cmd <= CMD_START;
                                when 1      => e_cmd <= CMD_TX; e_tx <= DEV_WR;
                                when 2      => e_cmd <= CMD_TX; e_tx <= t_reg;
                                when 4      => e_cmd <= CMD_TX; e_tx <= DEV_RD;
                                when 5      => e_cmd <= CMD_RX; e_ack <= '1';
                                when 6      => e_cmd <= CMD_RX; e_ack <= '0';
                                when others => e_cmd <= CMD_STOP;
                            end case;
                        else
                            case step is
                                when 0      => e_cmd <= CMD_START;
                                when 1      => e_cmd <= CMD_TX; e_tx <= DEV_WR;
                                when 2      => e_cmd <= CMD_TX; e_tx <= t_reg;
                                when 3      => e_cmd <= CMD_TX; e_tx <= t_val(15 downto 8);
                                when 4      => e_cmd <= CMD_TX; e_tx <= t_val(7 downto 0);
                                when others => e_cmd <= CMD_STOP;
                            end case;
                        end if;
                        state <= S_BUSY;

                    when S_BUSY =>
                        if e_done = '1' then
                            if e_cmd = CMD_TX and e_nack = '1' then
                                nack_r <= '1';
                                h_nack <= host;
                            end if;
                            if is_read and step = 5 then
                                if host = '1' then
                                    h_rdata(15 downto 8) <= e_rx;
                                else
                                    id_reg(15 downto 8) <= e_rx;
                                end if;
                            elsif is_read and step = 6 then
                                if host = '1' then
                                    h_rdata(7 downto 0) <= e_rx;
                                else
                                    id_reg(7 downto 0) <= e_rx;
                                end if;
                            end if;
                            if step = last_step then
                                step     <= 0;
                                wait_cnt <= 0;
                                state    <= S_GAP;
                            else
                                step  <= step + 1;
                                state <= S_ISSUE;
                            end if;
                        end if;

                    when S_GAP =>
                        if wait_cnt = GAP_CYCLES then
                            if host = '1' then
                                host  <= '0';
                                state <= S_IDLE;
                            elsif txn = LAST_TXN then
                                init_done <= '1';
                                state     <= S_IDLE;
                            else
                                txn   <= txn + 1;
                                state <= S_ISSUE;
                            end if;
                        else
                            wait_cnt <= wait_cnt + 1;
                        end if;

                    when S_IDLE =>
                        if req_valid = '1' then
                            host   <= '1';
                            h_read <= req_read;
                            h_reg  <= req_reg;
                            h_val  <= req_wdata;
                            h_nack <= '0';
                            step   <= 0;
                            state  <= S_ISSUE;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture rtl;
