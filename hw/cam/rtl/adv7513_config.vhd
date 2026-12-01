-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- ADV7513 HDMI transmitter setup over I2C (address 0x72) for the HDMI
-- preview: 24-bit RGB 4:4:4 input with separate syncs, HDMI output, no audio.
-- Register values: Terasic's DE25-Nano HDMI_TX demo (I2C_HDMI_Config.v) and
-- the fixed registers of the ADV7513 programming guide (also in Linux,
-- drivers/gpu/drm/bridge/adv7511).
--
-- Jobs, one at a time, each a sequence of single-register transactions:
--   SETUP  read the chip ID (0xF5/0xF6 = 0x75/0x11), then write SETUP_REGS
--   POLL   read 0x42 (bit 6 HPD, bit 5 monitor sense), 0x41 (bit 6 powered
--          down) and 0x3E (bits 7:2 detected VIC)
--   HOST   one read or write for the HPS, accepted while req_ready = '1'
-- SETUP runs POWERUP_CYCLES after reset (the ADV7513 wants 200 ms after
-- power-up), on reinit, and again whenever the transmitter may have lost its
-- registers (it resets most of them while HPD is low): INT asserted (not
-- within HOLDOFF_CYCLES of the last setup), a poll that finds it powered
-- down, or a NACK (retried every POLL_CYCLES). SETUP_REGS forces HPD high
-- (0xD6), enables only the HPD and monitor-sense interrupts and clears them,
-- which releases INT.
-- SCL is driven push-pull like on the sensor bus and in Terasic's demo (the
-- ADV7513 does not stretch the clock); SDA is open drain.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity adv7513_config is
    generic(
        CLK_HZ         : positive := 100_000_000;
        I2C_HZ         : positive := 100_000;
        POWERUP_CYCLES : positive := 20_000_000;   -- 200 ms at 100 MHz
        POLL_CYCLES    : positive := 25_000_000;   -- 250 ms
        HOLDOFF_CYCLES : positive := 5_000_000;    -- 50 ms
        GAP_CYCLES     : positive := 500
    );
    port(
        clk        : in  std_logic;
        rst        : in  std_logic;
        reinit     : in  std_logic;                      -- pulse: run SETUP again
        int_n      : in  std_logic;                      -- ADV7513 INT, active low, asynchronous
        scl_o      : out std_logic;
        sda_oe     : out std_logic;
        sda_i      : in  std_logic;
        configured : out std_logic;                      -- last SETUP finished without NACK
        id_ok      : out std_logic;                      -- chip ID was 0x7511
        nack       : out std_logic;                      -- NACK in the last SETUP or POLL
        setups     : out unsigned(7 downto 0);           -- SETUP runs (wraps)
        st_status  : out std_logic_vector(7 downto 0);   -- last 0x42
        st_power   : out std_logic_vector(7 downto 0);   -- last 0x41
        st_vic     : out std_logic_vector(7 downto 0);   -- last 0x3E
        req_valid  : in  std_logic;
        req_read   : in  std_logic;                      -- '1' read, '0' write
        req_reg    : in  std_logic_vector(7 downto 0);
        req_wdata  : in  std_logic_vector(7 downto 0);
        req_ready  : out std_logic;
        req_rdata  : out std_logic_vector(7 downto 0);   -- result of the last host read
        req_nack   : out std_logic                       -- NACK in the last host request
    );
end entity adv7513_config;

architecture rtl of adv7513_config is
    constant DEV_WR : std_logic_vector(7 downto 0) := x"72";
    constant DEV_RD : std_logic_vector(7 downto 0) := x"73";

    constant CMD_START : std_logic_vector(1 downto 0) := "00";
    constant CMD_STOP  : std_logic_vector(1 downto 0) := "01";
    constant CMD_TX    : std_logic_vector(1 downto 0) := "10";
    constant CMD_RX    : std_logic_vector(1 downto 0) := "11";

    type reg_write_t is record
        reg : std_logic_vector(7 downto 0);
        val : std_logic_vector(7 downto 0);
    end record;
    type reg_list_t is array (natural range <>) of reg_write_t;

    constant SETUP_REGS : reg_list_t := (
        (x"D6", x"C0"),   -- HPD source: always high (run without/before a monitor)
        (x"41", x"10"),   -- power up (bit 6 = 0)
        (x"98", x"03"),   -- fixed registers (programming guide 4.2.9)
        (x"9A", x"E0"),
        (x"9C", x"30"),
        (x"9D", x"61"),
        (x"A2", x"A4"),
        (x"A3", x"A4"),
        (x"E0", x"D0"),
        (x"F9", x"00"),
        (x"15", x"20"),   -- input ID 0: 24-bit RGB 4:4:4, separate syncs
        (x"16", x"30"),   -- output 4:4:4, 8 bit per colour
        (x"18", x"46"),   -- colour space converter off
        (x"40", x"80"),   -- general control packet on
        (x"49", x"A8"),   -- dither mode (Terasic)
        (x"55", x"12"),   -- AVI InfoFrame: RGB, active format present, underscanned
        (x"56", x"18"),   -- 4:3 picture, active format = picture
        (x"99", x"02"),   -- defaults per Terasic's demo
        (x"A5", x"04"),
        (x"AB", x"40"),
        (x"AF", x"16"),   -- HDMI mode
        (x"BA", x"60"),   -- no input clock delay (data is centred on the clock)
        (x"D1", x"FF"),
        (x"DE", x"10"),
        (x"E4", x"60"),
        (x"FA", x"7D"),
        (x"94", x"C0"),   -- interrupts: HPD and monitor sense only
        (x"95", x"00"),
        (x"96", x"F6")    -- clear pending interrupts (INT released)
    );

    constant N_SETUP  : natural := SETUP_REGS'length + 2;   -- + chip ID reads
    constant N_POLL   : natural := 3;
    constant RD_STEPS : natural := 7;   -- START 72 reg START 73 RX(NACK) STOP
    constant WR_STEPS : natural := 5;   -- START 72 reg val STOP

    function maxn(a, b : natural) return natural is
    begin
        if a > b then return a; else return b; end if;
    end function;
    constant WAIT_MAX : natural := maxn(POWERUP_CYCLES, GAP_CYCLES);

    type state_t is (S_POWERUP, S_IDLE, S_ISSUE, S_BUSY, S_GAP);
    type job_t is (J_SETUP, J_POLL, J_HOST);

    signal state      : state_t := S_POWERUP;
    signal job        : job_t := J_SETUP;
    signal tix        : natural range 0 to N_SETUP - 1 := 0;
    signal step       : natural range 0 to RD_STEPS - 1 := 0;
    signal wait_cnt   : natural range 0 to WAIT_MAX := 0;
    signal poll_cnt   : natural range 0 to POLL_CYCLES := 0;
    signal hold_cnt   : natural range 0 to HOLDOFF_CYCLES := 0;
    signal int_s      : std_logic_vector(1 downto 0) := "11";
    signal reinit_p   : std_logic := '0';
    signal need_setup : std_logic := '1';
    signal job_nack   : std_logic := '0';
    signal rx_last    : std_logic_vector(7 downto 0) := (others => '0');

    signal e_valid : std_logic := '0';
    signal e_cmd   : std_logic_vector(1 downto 0) := CMD_START;
    signal e_tx    : std_logic_vector(7 downto 0) := (others => '0');
    signal e_ack   : std_logic := '0';
    signal e_done  : std_logic;
    signal e_rx    : std_logic_vector(7 downto 0);
    signal e_nack  : std_logic;

    signal id_hi, id_lo  : std_logic_vector(7 downto 0) := (others => '0');
    signal st42, st41    : std_logic_vector(7 downto 0) := (others => '0');
    signal st3e          : std_logic_vector(7 downto 0) := (others => '0');
    signal configured_r  : std_logic := '0';
    signal id_ok_r       : std_logic := '0';
    signal nack_r        : std_logic := '0';
    signal setups_r      : unsigned(7 downto 0) := (others => '0');
    signal h_read        : std_logic := '0';
    signal h_reg, h_val  : std_logic_vector(7 downto 0) := (others => '0');
    signal h_rdata       : std_logic_vector(7 downto 0) := (others => '0');
    signal h_nack        : std_logic := '0';
begin
    configured <= configured_r;
    id_ok      <= id_ok_r;
    nack       <= nack_r;
    setups     <= setups_r;
    st_status  <= st42;
    st_power   <= st41;
    st_vic     <= st3e;
    req_ready  <= '1' when state = S_IDLE and reinit_p = '0' else '0';
    req_rdata  <= h_rdata;
    req_nack   <= h_nack;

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
        variable t_val     : std_logic_vector(7 downto 0);
        variable last_step : natural;
        variable job_len   : natural;
    begin
        if rising_edge(clk) then
            e_valid <= '0';
            int_s   <= int_s(0) & int_n;
            if reinit = '1' then
                reinit_p <= '1';
            end if;
            if poll_cnt /= 0 then
                poll_cnt <= poll_cnt - 1;
            end if;
            if hold_cnt /= 0 then
                hold_cnt <= hold_cnt - 1;
            end if;

            if rst = '1' then
                state        <= S_POWERUP;
                job          <= J_SETUP;
                tix          <= 0;
                step         <= 0;
                wait_cnt     <= 0;
                poll_cnt     <= 0;
                hold_cnt     <= 0;
                reinit_p     <= '0';
                need_setup   <= '1';
                configured_r <= '0';
                id_ok_r      <= '0';
                nack_r       <= '0';
                setups_r     <= (others => '0');
                st42         <= (others => '0');
                st41         <= (others => '0');
                st3e         <= (others => '0');
                h_rdata      <= (others => '0');
                h_nack       <= '0';
            else
                -- The transaction of the current job step
                t_val := (others => '0');
                case job is
                    when J_SETUP =>
                        job_len := N_SETUP;
                        if tix = 0 then
                            is_read := true;
                            t_reg   := x"F5";
                        elsif tix = 1 then
                            is_read := true;
                            t_reg   := x"F6";
                        else
                            is_read := false;
                            t_reg   := SETUP_REGS(tix - 2).reg;
                            t_val   := SETUP_REGS(tix - 2).val;
                        end if;
                    when J_POLL =>
                        job_len := N_POLL;
                        is_read := true;
                        if tix = 0 then
                            t_reg := x"42";
                        elsif tix = 1 then
                            t_reg := x"41";
                        else
                            t_reg := x"3E";
                        end if;
                    when J_HOST =>
                        job_len := 1;
                        is_read := h_read = '1';
                        t_reg   := h_reg;
                        t_val   := h_val;
                end case;
                if is_read then
                    last_step := RD_STEPS - 1;
                else
                    last_step := WR_STEPS - 1;
                end if;

                case state is
                    when S_POWERUP =>
                        if wait_cnt = POWERUP_CYCLES then
                            state <= S_IDLE;
                        else
                            wait_cnt <= wait_cnt + 1;
                        end if;

                    when S_IDLE =>
                        tix      <= 0;
                        step     <= 0;
                        job_nack <= '0';
                        if reinit_p = '1' or (req_valid = '0' and (need_setup = '1'
                                or (int_s(1) = '0' and hold_cnt = 0)
                                or (poll_cnt = 0 and configured_r = '0'))) then
                            job        <= J_SETUP;
                            reinit_p   <= '0';
                            need_setup <= '0';
                            poll_cnt   <= POLL_CYCLES;
                            state      <= S_ISSUE;
                        elsif req_valid = '1' then
                            job    <= J_HOST;
                            h_read <= req_read;
                            h_reg  <= req_reg;
                            h_val  <= req_wdata;
                            state  <= S_ISSUE;
                        elsif poll_cnt = 0 then
                            job      <= J_POLL;
                            poll_cnt <= POLL_CYCLES;
                            state    <= S_ISSUE;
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
                                when 5      => e_cmd <= CMD_RX;            -- single byte: NACK
                                when others => e_cmd <= CMD_STOP;
                            end case;
                        else
                            case step is
                                when 0      => e_cmd <= CMD_START;
                                when 1      => e_cmd <= CMD_TX; e_tx <= DEV_WR;
                                when 2      => e_cmd <= CMD_TX; e_tx <= t_reg;
                                when 3      => e_cmd <= CMD_TX; e_tx <= t_val;
                                when others => e_cmd <= CMD_STOP;
                            end case;
                        end if;
                        state <= S_BUSY;

                    when S_BUSY =>
                        if e_done = '1' then
                            if e_cmd = CMD_TX and e_nack = '1' then
                                job_nack <= '1';
                            end if;
                            if is_read and step = 5 then
                                rx_last <= e_rx;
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
                        if wait_cnt /= GAP_CYCLES then
                            wait_cnt <= wait_cnt + 1;
                        else
                            case job is
                                when J_SETUP =>
                                    if tix = 0 then
                                        id_hi <= rx_last;
                                    elsif tix = 1 then
                                        id_lo <= rx_last;
                                    end if;
                                when J_POLL =>
                                    if tix = 0 then
                                        st42 <= rx_last;
                                    elsif tix = 1 then
                                        st41 <= rx_last;
                                    else
                                        st3e <= rx_last;
                                    end if;
                                when J_HOST =>
                                    if h_read = '1' then
                                        h_rdata <= rx_last;
                                    end if;
                                    h_nack <= job_nack;
                            end case;

                            if tix /= job_len - 1 then
                                tix   <= tix + 1;
                                state <= S_ISSUE;
                            else
                                state <= S_IDLE;
                                case job is
                                    when J_SETUP =>
                                        configured_r <= not job_nack;
                                        nack_r       <= job_nack;
                                        setups_r     <= setups_r + 1;
                                        hold_cnt     <= HOLDOFF_CYCLES;
                                        if id_hi = x"75" and id_lo = x"11" then
                                            id_ok_r <= '1';
                                        else
                                            id_ok_r <= '0';
                                        end if;
                                    when J_POLL =>
                                        nack_r <= job_nack;
                                        if job_nack = '1' then
                                            configured_r <= '0';     -- retried at the next poll time
                                        elsif st41(6) = '1' then
                                            need_setup <= '1';       -- powered down: lost its setup
                                        end if;
                                    when J_HOST =>
                                        null;
                                end case;
                            end if;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture rtl;
