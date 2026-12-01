-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- =============================================================================
-- nn_accel_pkg.vhd
-- -----------------------------------------------------------------------------
-- Gemeinsame Konstanten fuer den NN-Beschleuniger (Registerkarte, Opcodes,
-- Festkomma-Format). Die Registerkarte MUSS mit sw/include/nn_accel_regs.h
-- uebereinstimmen.
--
-- Zahlenformat: vorzeichenbehaftetes Festkomma Q16.16 (32 Bit)
--   Wert = int32 / 65536.0
-- =============================================================================
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

package nn_accel_pkg is

  -- ---------------------------------------------------------------------------
  -- Allgemeine Parameter
  -- ---------------------------------------------------------------------------
  constant C_DATA_W    : positive := 32;   -- Breite Datenwort (LW-Bridge = 32 Bit)
  constant C_FRAC_BITS : natural  := 16;   -- Nachkommastellen Q16.16
  constant C_MAX_INPUTS: positive := 16;   -- max. Eingaenge des Neurons
  constant C_ADDR_W    : positive := 6;    -- Wortadresse: 64 Worte = 256 Byte

  -- Kennung zum Pruefen aus der Software ("NN" + Version 1.0)
  constant C_ID_VALUE  : std_logic_vector(31 downto 0) := x"4E4E0100";

  -- ---------------------------------------------------------------------------
  -- Registerkarte (Wortadressen; Byte-Offset = Wortadresse * 4)
  -- ---------------------------------------------------------------------------
  constant REG_ID      : natural := 16#00#;  -- 0x00 RO  Kennung
  constant REG_CTRL    : natural := 16#01#;  -- 0x04 WO  Bit0 START, Bit1 CLEAR
  constant REG_STATUS  : natural := 16#02#;  -- 0x08 RO  Bit0 BUSY,  Bit1 DONE
  constant REG_OPCODE  : natural := 16#03#;  -- 0x0C RW  Operation (siehe OP_*)
  constant REG_A       : natural := 16#04#;  -- 0x10 RW  Operand A (Q16.16)
  constant REG_B       : natural := 16#05#;  -- 0x14 RW  Operand B (Q16.16)
  constant REG_RESULT  : natural := 16#06#;  -- 0x18 RO  Ergebnis  (Q16.16)
  constant REG_CYCLES  : natural := 16#07#;  -- 0x1C RO  Rechentakte der letzten Op.
  constant REG_NINPUTS : natural := 16#08#;  -- 0x20 RW  Anzahl Eingaenge (1..16)
  constant REG_BIAS    : natural := 16#09#;  -- 0x24 RW  Bias (Q16.16)
  constant REG_ACT     : natural := 16#0A#;  -- 0x28 RW  Aktivierung (ACT_*)
  constant REG_X_BASE  : natural := 16#10#;  -- 0x40..0x7C RW  Eingangsvektor x[0..15]
  constant REG_W_BASE  : natural := 16#20#;  -- 0x80..0xBC RW  Gewichte w[0..15]

  -- Bits im CTRL-Register
  constant CTRL_START_BIT : natural := 0;
  constant CTRL_CLEAR_BIT : natural := 1;

  -- Bits im STATUS-Register
  constant STAT_BUSY_BIT  : natural := 0;
  constant STAT_DONE_BIT  : natural := 1;

  -- ---------------------------------------------------------------------------
  -- Opcodes
  -- ---------------------------------------------------------------------------
  constant OP_PASS   : natural := 0;  -- RESULT = A
  constant OP_ADD    : natural := 1;  -- RESULT = A + B           (saettigend)
  constant OP_MUL    : natural := 2;  -- RESULT = A * B           (Q16.16, saettigend)
  constant OP_NEURON : natural := 3;  -- RESULT = act(sum(x[i]*w[i]) + bias)

  -- Aktivierungsfunktionen
  constant ACT_NONE  : natural := 0;
  constant ACT_RELU  : natural := 1;

  -- ---------------------------------------------------------------------------
  -- Hilfsfunktionen
  -- ---------------------------------------------------------------------------
  -- Saettigt einen breiten vorzeichenbehafteten Wert auf 32 Bit
  function saturate32(v : signed) return signed;

end package nn_accel_pkg;

package body nn_accel_pkg is

  function saturate32(v : signed) return signed is
    constant C_MAX : signed(31 downto 0) := x"7FFFFFFF";
    constant C_MIN : signed(31 downto 0) := x"80000000";
  begin
    if v > resize(C_MAX, v'length) then
      return C_MAX;
    elsif v < resize(C_MIN, v'length) then
      return C_MIN;
    else
      return resize(v, 32);
    end if;
  end function saturate32;

end package body nn_accel_pkg;
