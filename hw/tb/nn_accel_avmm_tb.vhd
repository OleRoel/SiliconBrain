-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- =============================================================================
-- nn_accel_avmm_tb.vhd
-- -----------------------------------------------------------------------------
-- Selbstpruefende Testbench fuer nn_accel_avmm.
-- Simuliert die Avalon-MM-Zugriffe der HPS (ueber die LWH2F-Bridge) und
-- prueft PASS, ADD, MUL, NEURON (mit/ohne ReLU), Saettigung und CLEAR.
-- Nicht synthesefaehig (nur Simulation).
-- =============================================================================
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

use work.nn_accel_pkg.all;

entity nn_accel_avmm_tb is
end entity nn_accel_avmm_tb;

architecture sim of nn_accel_avmm_tb is

  constant CLK_PERIOD : time := 10 ns;  -- 100 MHz

  signal clk       : std_logic := '0';
  signal reset     : std_logic := '1';
  signal address   : std_logic_vector(C_ADDR_W-1 downto 0) := (others => '0');
  signal read      : std_logic := '0';
  signal write     : std_logic := '0';
  signal writedata : std_logic_vector(31 downto 0) := (others => '0');
  signal readdata  : std_logic_vector(31 downto 0);

  signal sim_done  : boolean := false;
  signal errors    : natural := 0;

  -- Reelle Zahl -> Q16.16
  function to_q(r : real) return std_logic_vector is
  begin
    return std_logic_vector(to_signed(integer(round(r * 65536.0)), 32));
  end function;

  -- Q16.16 -> reelle Zahl
  function from_q(v : std_logic_vector) return real is
  begin
    return real(to_integer(signed(v))) / 65536.0;
  end function;

begin

  clk <= not clk after CLK_PERIOD / 2 when not sim_done else '0';

  dut : entity work.nn_accel_avmm
    port map (
      clk              => clk,
      reset            => reset,
      avs_s0_address   => address,
      avs_s0_read      => read,
      avs_s0_write     => write,
      avs_s0_writedata => writedata,
      avs_s0_readdata  => readdata
    );

  stim : process

    -- Avalon-Schreibzugriff (1 Takt)
    procedure av_write(reg : natural; data : std_logic_vector(31 downto 0)) is
    begin
      wait until rising_edge(clk);
      address   <= std_logic_vector(to_unsigned(reg, C_ADDR_W));
      writedata <= data;
      write     <= '1';
      wait until rising_edge(clk);
      write     <= '0';
    end procedure;

    -- Avalon-Lesezugriff (readLatency = 1)
    procedure av_read(reg : natural; data : out std_logic_vector(31 downto 0)) is
    begin
      wait until rising_edge(clk);
      address <= std_logic_vector(to_unsigned(reg, C_ADDR_W));
      read    <= '1';
      wait until rising_edge(clk);
      read    <= '0';
      wait until rising_edge(clk);
      data := readdata;
    end procedure;

    -- START schreiben und auf DONE warten (mit Timeout)
    procedure run_and_wait is
      variable st : std_logic_vector(31 downto 0);
    begin
      av_write(REG_CTRL, x"00000001");
      for i in 0 to 200 loop
        av_read(REG_STATUS, st);
        exit when st(STAT_DONE_BIT) = '1';
        assert i < 200 report "Timeout: DONE wurde nicht gesetzt" severity failure;
      end loop;
    end procedure;

    -- Ergebnis mit Toleranz pruefen
    procedure check_result(name : string; expected : real) is
      variable rd  : std_logic_vector(31 downto 0);
      variable cyc : std_logic_vector(31 downto 0);
    begin
      av_read(REG_RESULT, rd);
      av_read(REG_CYCLES, cyc);
      if abs(from_q(rd) - expected) > 1.0e-3 then
        report name & ": FEHLER erwartet " & real'image(expected) &
               ", erhalten " & real'image(from_q(rd)) severity error;
        errors <= errors + 1;
      else
        report name & ": OK  (" & real'image(from_q(rd)) & ", " &
               integer'image(to_integer(unsigned(cyc))) & " Takte)";
      end if;
    end procedure;

    variable rd : std_logic_vector(31 downto 0);

    type real_arr is array (natural range <>) of real;
    constant X  : real_arr(0 to 3) := (1.0, -2.0, 0.5, 3.0);
    constant W  : real_arr(0 to 3) := (0.25, 1.5, -4.0, 2.0);
    -- Erwartet: 0.25 - 3.0 - 2.0 + 6.0 + bias(0.5) = 1.75

  begin
    -- Reset
    reset <= '1';
    wait for 5 * CLK_PERIOD;
    wait until rising_edge(clk);
    reset <= '0';

    -- Test 0: Kennung
    av_read(REG_ID, rd);
    assert rd = C_ID_VALUE report "ID falsch" severity error;
    report "ID: OK";

    -- Test 1: PASS
    av_write(REG_OPCODE, std_logic_vector(to_unsigned(OP_PASS, 32)));
    av_write(REG_A, to_q(-7.125));
    run_and_wait;
    check_result("PASS", -7.125);

    -- Test 2: ADD
    av_write(REG_OPCODE, std_logic_vector(to_unsigned(OP_ADD, 32)));
    av_write(REG_A, to_q(1.5));
    av_write(REG_B, to_q(2.25));
    run_and_wait;
    check_result("ADD", 3.75);

    -- Test 3: MUL
    av_write(REG_OPCODE, std_logic_vector(to_unsigned(OP_MUL, 32)));
    av_write(REG_A, to_q(-3.5));
    av_write(REG_B, to_q(2.0));
    run_and_wait;
    check_result("MUL", -7.0);

    -- Test 4: MUL mit Saettigung (20000 * 20000 > 32767.99)
    av_write(REG_A, to_q(20000.0));
    av_write(REG_B, to_q(20000.0));
    run_and_wait;
    check_result("MUL_SAT", 32767.9999847);

    -- Test 5: NEURON ohne Aktivierung
    av_write(REG_OPCODE, std_logic_vector(to_unsigned(OP_NEURON, 32)));
    av_write(REG_NINPUTS, std_logic_vector(to_unsigned(4, 32)));
    av_write(REG_BIAS, to_q(0.5));
    av_write(REG_ACT, std_logic_vector(to_unsigned(ACT_NONE, 32)));
    for i in X'range loop
      av_write(REG_X_BASE + i, to_q(X(i)));
      av_write(REG_W_BASE + i, to_q(W(i)));
    end loop;
    run_and_wait;
    check_result("NEURON", 1.75);

    -- Test 6: NEURON mit negativem Bias + ReLU -> 0
    av_write(REG_BIAS, to_q(-5.0));
    av_write(REG_ACT, std_logic_vector(to_unsigned(ACT_RELU, 32)));
    run_and_wait;
    check_result("NEURON_RELU", 0.0);

    -- Test 7: NEURON mit 1 Eingang
    av_write(REG_NINPUTS, std_logic_vector(to_unsigned(1, 32)));
    av_write(REG_BIAS, to_q(0.0));
    run_and_wait;
    check_result("NEURON_N1", 0.25);

    -- Test 8: CLEAR loescht Ergebnis und Vektoren
    av_write(REG_CTRL, x"00000002");
    av_read(REG_STATUS, rd);
    assert rd(STAT_DONE_BIT) = '0' report "CLEAR: DONE nicht geloescht" severity error;
    av_read(REG_X_BASE, rd);
    assert rd = x"00000000" report "CLEAR: x[0] nicht geloescht" severity error;
    check_result("CLEAR", 0.0);

    wait until rising_edge(clk);
    if errors = 0 then
      report "=== ALLE TESTS BESTANDEN ===";
    else
      report "=== " & integer'image(errors) & " TEST(S) FEHLGESCHLAGEN ===" severity error;
    end if;
    sim_done <= true;
    wait;
  end process stim;

end architecture sim;
