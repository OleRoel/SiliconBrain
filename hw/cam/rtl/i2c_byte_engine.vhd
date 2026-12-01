-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Minimal I2C master, one operation per command: START (also repeated START),
-- STOP, transmit byte (+ read ACK), receive byte (+ send ACK/NACK).
-- Each SCL period is split into four phases of CLK_HZ / (4 * I2C_HZ) cycles.
-- SCL is driven push-pull (the MT9P001 does not stretch the clock, same as the
-- Terasic demos); SDA is open-drain (sda_oe = '1' pulls the line low).
library ieee;
use ieee.std_logic_1164.all;

entity i2c_byte_engine is
    generic(
        CLK_HZ : positive := 50_000_000;
        I2C_HZ : positive := 100_000
    );
    port(
        clk       : in  std_logic;
        rst       : in  std_logic;
        cmd_valid : in  std_logic;                     -- accepted only while idle
        cmd       : in  std_logic_vector(1 downto 0);  -- see CMD_* constants
        tx_byte   : in  std_logic_vector(7 downto 0);
        rx_ack    : in  std_logic;                     -- RX: '1' = send ACK, '0' = NACK
        done      : out std_logic;                     -- one-cycle pulse per finished command
        rx_byte   : out std_logic_vector(7 downto 0);
        nack      : out std_logic;                     -- TX: slave did not acknowledge
        scl_o     : out std_logic;
        sda_oe    : out std_logic;
        sda_i     : in  std_logic
    );
end entity i2c_byte_engine;

architecture rtl of i2c_byte_engine is
    constant CMD_START : std_logic_vector(1 downto 0) := "00";
    constant CMD_STOP  : std_logic_vector(1 downto 0) := "01";
    constant CMD_TX    : std_logic_vector(1 downto 0) := "10";
    constant CMD_RX    : std_logic_vector(1 downto 0) := "11";

    constant QDIV : positive := CLK_HZ / (4 * I2C_HZ);

    signal div     : natural range 0 to QDIV - 1 := 0;
    signal phase   : natural range 0 to 3 := 0;
    signal bit_idx : natural range 0 to 8 := 0;
    signal active  : std_logic := '0';
    signal cur     : std_logic_vector(1 downto 0) := CMD_START;
    signal shreg   : std_logic_vector(7 downto 0) := (others => '0');
    signal ack_lvl : std_logic := '0';
    signal scl     : std_logic := '1';
    signal sda     : std_logic := '1';            -- wanted SDA level, '1' = released
    signal sda_s   : std_logic_vector(1 downto 0) := "11";
begin
    scl_o   <= scl;
    sda_oe  <= not sda;
    rx_byte <= shreg;

    process(clk)
    begin
        if rising_edge(clk) then
            sda_s <= sda_s(0) & sda_i;
            done  <= '0';

            if rst = '1' then
                active  <= '0';
                scl     <= '1';
                sda     <= '1';
                div     <= 0;
                phase   <= 0;
                bit_idx <= 0;
                nack    <= '0';
            elsif active = '0' then
                if cmd_valid = '1' then
                    active  <= '1';
                    cur     <= cmd;
                    div     <= 0;
                    phase   <= 0;
                    bit_idx <= 0;
                    shreg   <= tx_byte;
                    ack_lvl <= not rx_ack;
                    if cmd = CMD_TX then
                        nack <= '0';
                    end if;
                end if;
            elsif div /= QDIV - 1 then
                div <= div + 1;
            else
                div <= 0;
                if phase = 3 then
                    phase <= 0;
                else
                    phase <= phase + 1;
                end if;

                case cur is
                    when CMD_START =>
                        case phase is
                            when 0 => sda <= '1';
                            when 1 => scl <= '1';
                            when 2 => sda <= '0';
                            when others =>
                                scl    <= '0';
                                active <= '0';
                                done   <= '1';
                        end case;

                    when CMD_STOP =>
                        case phase is
                            when 0 => sda <= '0';
                            when 1 => scl <= '1';
                            when 2 => sda <= '1';
                            when others =>
                                active <= '0';
                                done   <= '1';
                        end case;

                    when others =>      -- CMD_TX, CMD_RX: 8 data bits + ACK bit
                        case phase is
                            when 0 =>
                                if bit_idx < 8 then
                                    if cur = CMD_TX then
                                        sda <= shreg(7);
                                    else
                                        sda <= '1';
                                    end if;
                                elsif cur = CMD_TX then
                                    sda <= '1';           -- release for the slave's ACK
                                else
                                    sda <= ack_lvl;
                                end if;
                            when 1 =>
                                scl <= '1';
                            when 2 =>
                                if bit_idx < 8 then
                                    if cur = CMD_RX then
                                        shreg <= shreg(6 downto 0) & sda_s(1);
                                    end if;
                                elsif cur = CMD_TX then
                                    nack <= sda_s(1);
                                end if;
                            when others =>
                                scl <= '0';
                                if bit_idx = 8 then
                                    active <= '0';
                                    done   <= '1';
                                else
                                    if cur = CMD_TX then
                                        shreg <= shreg(6 downto 0) & '0';
                                    end if;
                                    bit_idx <= bit_idx + 1;
                                end if;
                        end case;
                end case;
            end if;
        end if;
    end process;
end architecture rtl;
