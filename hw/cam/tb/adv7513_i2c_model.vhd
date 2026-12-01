-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Behavioural ADV7513 I2C slave for the HDMI testbench: address 0x72, 8-bit
-- register pointer with auto-increment, 8-bit registers.
--   0xF5/0xF6  chip ID 0x75/0x11 (read only)
--   0x42       status, read only: 0x60 (HPD and monitor sense high)
--   0x41       0x50 after reset (bit 6: powered down)
--   0x94       interrupt enables, 0xC0 after reset
--   0x96       interrupts, write 1 to clear
-- INT (open drain) is low while (0x96 and 0x94) /= 0. A rising edge on
-- 'hotplug' does what the chip does when HPD drops and returns: registers
-- back to their reset values, HPD interrupt pending (INT low).
library ieee;
use ieee.std_logic_1164.all;

package adv7513_model_pkg is
    type reg8_file_t is array (0 to 255) of std_logic_vector(7 downto 0);
    constant ADV_INIT : reg8_file_t := (16#41# => x"50", 16#42# => x"60", 16#94# => x"C0",
                                        16#F5# => x"75", 16#F6# => x"11", others => x"00");
end package adv7513_model_pkg;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.adv7513_model_pkg.all;

entity adv7513_i2c_model is
    port(
        scl     : in    std_logic;
        sda     : inout std_logic := 'Z';
        int_n   : out   std_logic;
        hotplug : in    std_logic := '0';
        regs    : out   reg8_file_t
    );
end entity adv7513_i2c_model;

architecture sim of adv7513_i2c_model is
    signal regfile : reg8_file_t := ADV_INIT;
begin
    regs  <= regfile;
    int_n <= '0' when (regfile(16#96#) and regfile(16#94#)) /= x"00" else 'Z';

    slave : process
        variable sd, sc     : std_logic;
        variable active     : boolean := false;
        variable bitc       : natural := 0;
        variable byte_no    : natural := 0;
        variable rw         : std_logic := '0';
        variable sh         : std_logic_vector(7 downto 0);
        variable outb       : std_logic_vector(7 downto 0);
        variable ptr        : natural range 0 to 255 := 0;
        variable master_ack : std_logic := '1';
        variable selected   : boolean := false;
        variable seen_rise  : boolean := false;   -- SCL fall after START is not a bit end
    begin
        sda <= 'Z';
        loop
            wait on scl, sda, hotplug;
            sd := to_x01(sda);
            sc := to_x01(scl);
            if hotplug'event and hotplug = '1' then
                regfile <= ADV_INIT;
                regfile(16#96#) <= x"80";
                active := false;
                sda <= 'Z';
            elsif sc = '1' and sda'event and sd = '0' then           -- (repeated) START
                active := true; bitc := 0; byte_no := 0; selected := false;
                seen_rise := false;
                sda <= 'Z';
            elsif sc = '1' and sda'event and sd = '1' then           -- STOP
                active := false;
                sda <= 'Z';
            elsif active and scl'event and sc = '1' then             -- sample on SCL rise
                seen_rise := true;
                if bitc < 8 then
                    if not (rw = '1' and byte_no > 0) then
                        sh := sh(6 downto 0) & sd;
                    end if;
                elsif rw = '1' and byte_no > 0 then
                    master_ack := sd;
                end if;
            elsif active and scl'event and sc = '0' and seen_rise then   -- advance on SCL fall
                seen_rise := false;
                if bitc < 7 then
                    bitc := bitc + 1;
                    if rw = '1' and byte_no > 0 and selected then
                        if outb(7 - bitc) = '0' then sda <= '0'; else sda <= 'Z'; end if;
                    end if;
                elsif bitc = 7 then
                    bitc := 8;
                    sda <= 'Z';
                    if byte_no = 0 then
                        selected := sh(7 downto 1) = "0111001";      -- 0x72 >> 1
                        rw := sh(0);
                        if selected then sda <= '0'; end if;
                    elsif rw = '0' and selected then
                        sda <= '0';
                        if byte_no = 1 then
                            ptr := to_integer(unsigned(sh));
                        else
                            case ptr is
                                when 16#42# | 16#F5# | 16#F6# => null;            -- read only
                                when 16#96# => regfile(ptr) <= regfile(ptr) and not sh;
                                when others => regfile(ptr) <= sh;
                            end case;
                            ptr := (ptr + 1) mod 256;
                        end if;
                    end if;
                else                                                 -- end of ACK bit
                    bitc := 0;
                    byte_no := byte_no + 1;
                    sda <= 'Z';
                    if rw = '1' and selected and (byte_no = 1 or master_ack = '0') then
                        outb := regfile(ptr);
                        ptr := (ptr + 1) mod 256;
                        if outb(7) = '0' then sda <= '0'; else sda <= 'Z'; end if;
                    elsif rw = '1' then
                        selected := false;                           -- master NACK: stop sending
                    end if;
                end if;
            end if;
        end loop;
    end process;
end architecture sim;
