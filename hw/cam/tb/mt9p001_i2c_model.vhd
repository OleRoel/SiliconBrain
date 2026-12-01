-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Behavioural MT9P001 I2C slave for the camera testbenches: address 0xBA,
-- 8-bit register pointer with auto-increment, 16-bit data (MSB first),
-- CHIP_VERSION (reg 0x00) = 0x1801. The register file is an output so that
-- testbenches can check what the design wrote; reset_n = '0' restores the
-- power-up contents like the sensor's RESET_BAR pin. SDA is open drain (the
-- testbench provides the pull-up).
library ieee;
use ieee.std_logic_1164.all;

package mt9p001_model_pkg is
    type regfile_t is array (0 to 255) of std_logic_vector(15 downto 0);
    constant REGFILE_INIT : regfile_t := (0 => x"1801", others => x"0000");
end package mt9p001_model_pkg;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.mt9p001_model_pkg.all;

entity mt9p001_i2c_model is
    port(
        scl     : in    std_logic;
        sda     : inout std_logic := 'Z';
        reset_n : in    std_logic := '1';
        regs    : out   regfile_t
    );
end entity mt9p001_i2c_model;

architecture sim of mt9p001_i2c_model is
    signal regfile : regfile_t := REGFILE_INIT;
begin
    regs <= regfile;

    slave : process
        variable sd, sc     : std_logic;
        variable active     : boolean := false;
        variable bitc       : natural := 0;
        variable byte_no    : natural := 0;
        variable rw         : std_logic := '0';
        variable sh         : std_logic_vector(7 downto 0);
        variable outb       : std_logic_vector(7 downto 0);
        variable ptr        : natural range 0 to 255 := 0;
        variable hi         : std_logic_vector(7 downto 0);
        variable master_ack : std_logic := '1';
        variable selected   : boolean := false;
        variable seen_rise  : boolean := false;   -- SCL fall after START is not a bit end
    begin
        sda <= 'Z';
        loop
            wait on scl, sda, reset_n;
            sd := to_x01(sda);
            sc := to_x01(scl);
            if reset_n = '0' then
                regfile <= REGFILE_INIT;
                active  := false;
                sda     <= 'Z';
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
                        selected := sh(7 downto 1) = "1011101";      -- 0xBA >> 1
                        rw := sh(0);
                        if selected then sda <= '0'; end if;
                    elsif rw = '0' and selected then
                        sda <= '0';
                        if byte_no = 1 then
                            ptr := to_integer(unsigned(sh));
                        elsif byte_no mod 2 = 0 then
                            hi := sh;
                        else
                            regfile(ptr) <= hi & sh;
                            ptr := (ptr + 1) mod 256;
                        end if;
                    end if;
                else                                                 -- end of ACK bit
                    bitc := 0;
                    byte_no := byte_no + 1;
                    sda <= 'Z';
                    if rw = '1' and selected and (byte_no = 1 or master_ack = '0') then
                        if byte_no mod 2 = 1 then
                            outb := regfile(ptr)(15 downto 8);
                        else
                            outb := regfile(ptr)(7 downto 0);
                            ptr := (ptr + 1) mod 256;
                        end if;
                        if outb(7) = '0' then sda <= '0'; else sda <= 'Z'; end if;
                    elsif rw = '1' then
                        selected := false;                           -- master NACK: stop sending
                    end if;
                end if;
            end if;
        end loop;
    end process;
end architecture sim;
