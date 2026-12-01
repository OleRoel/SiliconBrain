-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- =============================================================================
-- nn_accel_avmm.vhd
-- -----------------------------------------------------------------------------
-- Einfacher Datenprozessor / Neuronen-Beschleuniger mit Avalon-MM-Slave.
-- Wird in Platform Designer an die Lightweight-HPS-to-FPGA-Bridge (LWH2F)
-- des Agilex 5 HPS angeschlossen (Basisadresse aus Sicht der CPU 0x2000_0000
-- + Offset in Platform Designer). Die Interconnect-Logik von Platform Designer
-- uebersetzt AXI (HPS) <-> Avalon-MM (dieser Baustein) automatisch.
--
-- Funktionsweise:
--   1. Software schreibt Operanden (A, B bzw. x[], w[], BIAS) und OPCODE.
--   2. Software schreibt CTRL.START = 1.
--   3. Die FSM rechnet ueber einen gemeinsamen MAC-Datenpfad (Multiply-
--      Accumulate, 1 Produkt pro Takt, 1 Pipeline-Stufe).
--   4. STATUS.DONE = 1 -> Software liest RESULT (und optional CYCLES).
--
-- Alle Operationen werden auf den MAC-Datenpfad abgebildet:
--   PASS  : acc = A << 16                          , 0 Produkte
--   ADD   : acc = (A + B) << 16                    , 0 Produkte
--   MUL   : acc = 0          + A*B                 , 1 Produkt
--   NEURON: acc = BIAS << 16 + sum(x[i]*w[i])      , N Produkte
--   RESULT = saettige32(acc >> 16), bei NEURON optional ReLU.
--
-- Taktschema : ein Takt (clk), nur rising_edge, synchroner High-aktiver Reset.
-- Avalon-MM  : readLatency = 1 (readdata registriert), kein waitrequest.
-- =============================================================================
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

use work.nn_accel_pkg.all;

entity nn_accel_avmm is
  port (
    -- Takt & Reset (aus Platform Designer, z.B. Takt der LWH2F-Bridge)
    clk                : in  std_logic;
    reset              : in  std_logic;  -- synchron, High-aktiv

    -- Avalon-MM Slave (Wortadressierung, 32 Bit)
    avs_s0_address     : in  std_logic_vector(C_ADDR_W-1 downto 0);
    avs_s0_read        : in  std_logic;
    avs_s0_write       : in  std_logic;
    avs_s0_writedata   : in  std_logic_vector(C_DATA_W-1 downto 0);
    avs_s0_readdata    : out std_logic_vector(C_DATA_W-1 downto 0)
  );
end entity nn_accel_avmm;

architecture rtl of nn_accel_avmm is

  -- ---------------------------------------------------------------------------
  -- Typen & Konstanten
  -- ---------------------------------------------------------------------------
  -- Akkumulator: 64 Bit Produkt (Q32.32) + 8 Bit Reserve gegen Ueberlauf
  constant C_ACC_W  : positive := 2 * C_DATA_W + 8;

  type vec_t   is array (0 to C_MAX_INPUTS-1) of signed(C_DATA_W-1 downto 0);
  type state_t is (S_IDLE, S_MAC, S_DRAIN, S_FINISH);

  -- ---------------------------------------------------------------------------
  -- Konfigurations-/Operanden-Register (von der Software beschreibbar)
  -- ---------------------------------------------------------------------------
  signal opcode_r  : unsigned(1 downto 0)            := (others => '0');
  signal a_r       : signed(C_DATA_W-1 downto 0)     := (others => '0');
  signal b_r       : signed(C_DATA_W-1 downto 0)     := (others => '0');
  signal ninputs_r : unsigned(4 downto 0)            := to_unsigned(1, 5);
  signal bias_r    : signed(C_DATA_W-1 downto 0)     := (others => '0');
  signal act_r     : std_logic                       := '0';  -- '1' = ReLU
  signal x_r       : vec_t                           := (others => (others => '0'));
  signal w_r       : vec_t                           := (others => (others => '0'));

  -- ---------------------------------------------------------------------------
  -- Status-/Ergebnis-Register (nur lesbar)
  -- ---------------------------------------------------------------------------
  signal busy_r    : std_logic                       := '0';
  signal done_r    : std_logic                       := '0';
  signal result_r  : signed(C_DATA_W-1 downto 0)     := (others => '0');
  signal cycles_r  : unsigned(C_DATA_W-1 downto 0)   := (others => '0');

  -- ---------------------------------------------------------------------------
  -- Rechenwerk (FSM + MAC-Pipeline)
  -- ---------------------------------------------------------------------------
  signal state     : state_t                         := S_IDLE;
  signal idx       : natural range 0 to C_MAX_INPUTS-1 := 0;   -- aktueller Term
  signal terms     : unsigned(4 downto 0)            := (others => '0'); -- Anzahl Produkte
  signal is_neuron : std_logic                       := '0';
  signal prod_r    : signed(2*C_DATA_W-1 downto 0)   := (others => '0'); -- Pipeline-Register
  signal prod_vld  : std_logic                       := '0';
  signal acc       : signed(C_ACC_W-1 downto 0)      := (others => '0');

  -- Operanden-Multiplexer fuer den Multiplizierer
  signal mul_x     : signed(C_DATA_W-1 downto 0);
  signal mul_w     : signed(C_DATA_W-1 downto 0);

begin

  -- ---------------------------------------------------------------------------
  -- Operandenauswahl: MUL nutzt A*B, NEURON nutzt x[idx]*w[idx]
  -- ---------------------------------------------------------------------------
  mul_x <= a_r when is_neuron = '0' else x_r(idx);
  mul_w <= b_r when is_neuron = '0' else w_r(idx);

  -- ---------------------------------------------------------------------------
  -- Hauptprozess: Registerschreibzugriffe + Rechen-FSM
  -- (ein Prozess, damit alle Register genau einen Treiber haben)
  -- ---------------------------------------------------------------------------
  p_main : process (clk)
    variable v_addr : natural range 0 to 2**C_ADDR_W-1;
    variable v_wd   : std_logic_vector(C_DATA_W-1 downto 0);
    variable v_n    : unsigned(C_DATA_W-1 downto 0);
    variable v_res  : signed(C_DATA_W-1 downto 0);
  begin
    if rising_edge(clk) then
      if reset = '1' then
        -- Synchroner Reset aller Register
        opcode_r  <= (others => '0');
        a_r       <= (others => '0');
        b_r       <= (others => '0');
        ninputs_r <= to_unsigned(1, ninputs_r'length);
        bias_r    <= (others => '0');
        act_r     <= '0';
        x_r       <= (others => (others => '0'));
        w_r       <= (others => (others => '0'));
        busy_r    <= '0';
        done_r    <= '0';
        result_r  <= (others => '0');
        cycles_r  <= (others => '0');
        state     <= S_IDLE;
        idx       <= 0;
        terms     <= (others => '0');
        is_neuron <= '0';
        prod_r    <= (others => '0');
        prod_vld  <= '0';
        acc       <= (others => '0');
      else
        v_addr := to_integer(unsigned(avs_s0_address));
        v_wd   := avs_s0_writedata;

        -- ---------------------------------------------------------------------
        -- Avalon-Schreibzugriffe auf Operanden (nur wenn Rechenwerk frei ist)
        -- ---------------------------------------------------------------------
        if avs_s0_write = '1' and busy_r = '0' then
          case v_addr is
            when REG_OPCODE =>
              opcode_r <= unsigned(v_wd(1 downto 0));
            when REG_A =>
              a_r <= signed(v_wd);
            when REG_B =>
              b_r <= signed(v_wd);
            when REG_NINPUTS =>
              -- Begrenzen auf gueltigen Bereich 1..C_MAX_INPUTS
              v_n := unsigned(v_wd);
              if v_n = 0 then
                ninputs_r <= to_unsigned(1, ninputs_r'length);
              elsif v_n > C_MAX_INPUTS then
                ninputs_r <= to_unsigned(C_MAX_INPUTS, ninputs_r'length);
              else
                ninputs_r <= v_n(ninputs_r'range);
              end if;
            when REG_BIAS =>
              bias_r <= signed(v_wd);
            when REG_ACT =>
              act_r <= v_wd(0);
            when REG_X_BASE to REG_X_BASE + C_MAX_INPUTS - 1 =>
              x_r(v_addr - REG_X_BASE) <= signed(v_wd);
            when REG_W_BASE to REG_W_BASE + C_MAX_INPUTS - 1 =>
              w_r(v_addr - REG_W_BASE) <= signed(v_wd);
            when others =>
              null;  -- RO-Register / unbelegte Adressen ignorieren
          end case;
        end if;

        -- ---------------------------------------------------------------------
        -- Rechen-FSM
        -- ---------------------------------------------------------------------
        case state is

          when S_IDLE =>
            prod_vld <= '0';
            if avs_s0_write = '1' and v_addr = REG_CTRL
               and v_wd(CTRL_START_BIT) = '1' and v_wd(CTRL_CLEAR_BIT) = '0' then
              busy_r   <= '1';
              done_r   <= '0';
              cycles_r <= (others => '0');
              idx      <= 0;

              -- Initialwert des Akkumulators und Anzahl Produkte je Opcode
              case to_integer(opcode_r) is
                when OP_ADD =>
                  acc <= shift_left(resize(resize(a_r, C_DATA_W+1) + resize(b_r, C_DATA_W+1), C_ACC_W), C_FRAC_BITS);
                  terms     <= (others => '0');
                  is_neuron <= '0';
                when OP_MUL =>
                  acc       <= (others => '0');
                  terms     <= to_unsigned(1, terms'length);
                  is_neuron <= '0';
                when OP_NEURON =>
                  acc       <= shift_left(resize(bias_r, C_ACC_W), C_FRAC_BITS);
                  terms     <= ninputs_r;
                  is_neuron <= '1';
                when others =>  -- OP_PASS
                  acc       <= shift_left(resize(a_r, C_ACC_W), C_FRAC_BITS);
                  terms     <= (others => '0');
                  is_neuron <= '0';
              end case;

              if opcode_r = OP_MUL or opcode_r = OP_NEURON then
                state <= S_MAC;
              else
                state <= S_DRAIN;
              end if;
            end if;

          when S_MAC =>
            -- Stufe 1: Produkt registrieren; Stufe 2: vorheriges Produkt aufaddieren
            prod_r   <= mul_x * mul_w;
            prod_vld <= '1';
            if prod_vld = '1' then
              acc <= acc + resize(prod_r, C_ACC_W);
            end if;
            if idx = to_integer(terms) - 1 then
              state <= S_DRAIN;
            else
              idx <= idx + 1;
            end if;

          when S_DRAIN =>
            -- Letztes Produkt aus der Pipeline aufaddieren
            if prod_vld = '1' then
              acc <= acc + resize(prod_r, C_ACC_W);
            end if;
            prod_vld <= '0';
            state    <= S_FINISH;

          when S_FINISH =>
            -- Q32.32 -> Q16.16 (arithmetischer Shift), saettigen, Aktivierung
            v_res := saturate32(shift_right(acc, C_FRAC_BITS));
            if is_neuron = '1' and act_r = '1' and v_res < 0 then
              v_res := (others => '0');  -- ReLU
            end if;
            result_r <= v_res;
            busy_r   <= '0';
            done_r   <= '1';
            state    <= S_IDLE;

        end case;

        -- Taktzaehler fuer Latenzmessung
        if busy_r = '1' then
          cycles_r <= cycles_r + 1;
        end if;

        -- ---------------------------------------------------------------------
        -- CTRL.CLEAR: bricht laufende Berechnung ab und loescht Status,
        -- Ergebnis und Vektoren (hoechste Prioritaet, ueberschreibt obiges)
        -- ---------------------------------------------------------------------
        if avs_s0_write = '1' and v_addr = REG_CTRL and v_wd(CTRL_CLEAR_BIT) = '1' then
          busy_r   <= '0';
          done_r   <= '0';
          result_r <= (others => '0');
          cycles_r <= (others => '0');
          bias_r   <= (others => '0');
          x_r      <= (others => (others => '0'));
          w_r      <= (others => (others => '0'));
          prod_vld <= '0';
          state    <= S_IDLE;
        end if;
      end if;
    end if;
  end process p_main;

  -- ---------------------------------------------------------------------------
  -- Leseprozess: registrierter Lesepfad (readLatency = 1)
  -- ---------------------------------------------------------------------------
  p_read : process (clk)
    variable v_addr : natural range 0 to 2**C_ADDR_W-1;
  begin
    if rising_edge(clk) then
      if reset = '1' then
        avs_s0_readdata <= (others => '0');
      elsif avs_s0_read = '1' then
        v_addr := to_integer(unsigned(avs_s0_address));
        avs_s0_readdata <= (others => '0');
        case v_addr is
          when REG_ID      => avs_s0_readdata <= C_ID_VALUE;
          when REG_STATUS  =>
            avs_s0_readdata(STAT_BUSY_BIT) <= busy_r;
            avs_s0_readdata(STAT_DONE_BIT) <= done_r;
          when REG_OPCODE  => avs_s0_readdata(1 downto 0) <= std_logic_vector(opcode_r);
          when REG_A       => avs_s0_readdata <= std_logic_vector(a_r);
          when REG_B       => avs_s0_readdata <= std_logic_vector(b_r);
          when REG_RESULT  => avs_s0_readdata <= std_logic_vector(result_r);
          when REG_CYCLES  => avs_s0_readdata <= std_logic_vector(cycles_r);
          when REG_NINPUTS => avs_s0_readdata(4 downto 0) <= std_logic_vector(ninputs_r);
          when REG_BIAS    => avs_s0_readdata <= std_logic_vector(bias_r);
          when REG_ACT     => avs_s0_readdata(0) <= act_r;
          when REG_X_BASE to REG_X_BASE + C_MAX_INPUTS - 1 =>
            avs_s0_readdata <= std_logic_vector(x_r(v_addr - REG_X_BASE));
          when REG_W_BASE to REG_W_BASE + C_MAX_INPUTS - 1 =>
            avs_s0_readdata <= std_logic_vector(w_r(v_addr - REG_W_BASE));
          when others      => null;  -- CTRL und unbelegte Adressen lesen 0
        end case;
      end if;
    end if;
  end process p_read;

end architecture rtl;
