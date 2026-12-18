-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- End-to-end testbench for the HDMI preview: cam_nn with the real
-- Clash nn_core (build/vhdl, 'make vhdl'), the MT9P001 and ADV7513 I2C models
-- and a 25.2 MHz video clock, 640x480 camera geometry with 16x16 blocks.
--
--   * ADV7513 setup: chip ID, key registers, INT released; HDMI_I2C register
--     access; status poll (HPD, monitor sense); setup again after a hot-plug
--     interrupt (the chip resets its registers)
--   * video timing, all frames: 800 x 525, 640 x 480 active, HSYNC 96 and
--     VSYNC 2 lines (negative), VSYNC edges at the HSYNC leading edge
--   * one camera frame made from an MNIST image of golden.txt (as cam_nn_tb:
--     block value 4000 - 15 p plus a Bayer pattern, other values outside the
--     window) is classified; then whole HDMI frames are captured and every
--     pixel is compared with a model of the screen: camera image from the
--     2x2 quad sums with the frame's levels (dimmed outside the window),
--     window border, network input at 3x, digit, labels, score bars (golden
--     outputs), the info box (NN_CYCLES = the cycles of golden.txt,
--     FRAME_TIME = the FVAL period measured here, their ratio), once
--     with FEED on and once with FEED off + RAW preview
--   * the scores and the result word in the camera block's IMAGE words
--   * GRAB: the next frame (another image) is kept in the preview buffer, a
--     frame after it does not overwrite it; all 76,800 buffer words read
--     through FB_ADDR / FB_DATA and compared with the 2x2 quad sums
-- The first captured frame is written to PPM (hw/cam/sim/hdmi_frame.ppm).
-- Run: hw/cam/sim/run_sim.sh
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.mt9p001_model_pkg.all;
use work.adv7513_model_pkg.all;
use work.hdmi_layout_pkg.all;

entity cam_hdmi_tb is
    generic(
        GOLDEN : string := "../../../nn/generated/golden.txt";
        CLK_HZ : positive := 100_000_000;
        PPM    : string := "hdmi_frame.ppm"
    );
end entity cam_hdmi_tb;

architecture sim of cam_hdmi_tb is
    constant CLK_PERIOD  : time := 1 sec / CLK_HZ;
    constant PIX_PERIOD  : time := 20.1 ns;      -- ~50 MHz, drifts against clk
    constant VCLK_PERIOD : time := 39.683 ns;    -- 25.2 MHz
    constant NP      : positive := 640;
    constant NL      : positive := 480;
    constant B       : positive := 16;
    constant X0      : natural  := 96;
    constant Y0      : natural  := 16;
    constant WIN     : positive := 28 * B;
    constant HB      : positive := 32;
    constant VB      : positive := 3 * (NP + HB);
    constant MIN_RANGE_DEF : natural := 64 * B * B;
    constant HDMI_POLL : positive := 300_000;    -- 3 ms

    -- camera block register offsets (bytes)
    constant R_CTRL    : natural := 16#004#;
    constant R_STATUS  : natural := 16#008#;
    constant R_SEQ     : natural := 16#034#;
    constant R_RESULT  : natural := 16#038#;
    constant R_HDMI_I2C: natural := 16#040#;
    constant R_VFRAMES : natural := 16#044#;
    constant R_HDMI_INFO : natural := 16#048#;
    constant R_FRAME_TIME : natural := 16#01C#;
    constant R_NN_CYCLES  : natural := 16#064#;
    constant R_GRAB    : natural := 16#068#;
    constant R_FB_ADDR : natural := 16#06C#;
    constant R_FB_DATA : natural := 16#070#;
    constant R_IMAGE   : natural := 16#400#;

    type img_t is array (0 to 783) of natural range 0 to 255;
    type int10_t is array (0 to 9) of integer;
    subtype word_t is std_logic_vector(31 downto 0);

    signal clk      : std_logic := '0';
    signal pixclk   : std_logic := '0';
    signal vclk     : std_logic := '0';
    signal rst      : std_logic := '1';
    signal sim_end  : boolean := false;

    signal avs_address   : std_logic_vector(8 downto 0) := (others => '0');
    signal avs_read      : std_logic := '0';
    signal avs_write     : std_logic := '0';
    signal avs_writedata : word_t := (others => '0');
    signal avs_readdata  : word_t;

    signal avm_address   : std_logic_vector(13 downto 0);
    signal avm_read      : std_logic;
    signal avm_write     : std_logic;
    signal avm_writedata : word_t;
    signal avm_rdv       : std_logic := '0';
    signal nn_rdata      : word_t;

    signal fval, lval    : std_logic := '0';
    signal data          : std_logic_vector(11 downto 0) := (others => '0');
    signal xclkin, sens_reset_n, trigger, sclk : std_logic;
    signal sdata         : std_logic;
    signal cam_regs      : regfile_t;

    signal hdmi_d        : std_logic_vector(23 downto 0);
    signal hdmi_de       : std_logic;
    signal hdmi_hs       : std_logic;
    signal hdmi_vs       : std_logic;
    signal hdmi_scl      : std_logic;
    signal hdmi_sda      : std_logic;
    signal hdmi_int_n    : std_logic;
    signal hotplug       : std_logic := '0';
    signal adv           : reg8_file_t;

    -- frame generator
    signal gen_req       : boolean := false;
    signal gen_ack       : boolean := false;
    signal gen_img       : img_t := (others => 0);

    -- capture / screen model
    signal cap_req       : boolean := false;
    signal cap_ack       : boolean := false;
    signal cap_errors    : natural := 0;
    signal cap_ppm       : boolean := false;
    signal e_feed        : boolean := false;
    signal e_show        : boolean := false;
    signal e_base        : integer := 0;
    signal e_m           : integer := 64;
    signal e_arg         : integer := 0;
    signal e_scores      : int10_t := (others => 0);
    signal e_cyc         : integer := 0;                 -- info box: nn_core cycles
    signal e_per         : integer := 0;                 -- info box: camera frame period
    signal t_per         : integer := 0;                 -- clk cycles between the last two FVAL rises

    -- timing monitor
    signal mon_on        : boolean := false;
    signal mon_errors    : natural := 0;
    signal mon_frames    : natural := 0;

    -- Camera sample of the synthetic frame (same as cam_nn_tb)
    function pixel(img : img_t; col, row : natural) return natural is
        variable p, v : integer;
    begin
        if col >= X0 and col < X0 + WIN and row >= Y0 and row < Y0 + WIN then
            p := img(((row - Y0) / B) * 28 + (col - X0) / B);
            v := 4000 - 15 * p;
            if row mod 2 = 0 then
                if col mod 2 = 0 then v := v + 8; else v := v - 8; end if;
            else
                if col mod 2 = 0 then v := v + 5; else v := v - 5; end if;
            end if;
            return v;
        else
            return (col * 37 + row * 11) mod 4096;
        end if;
    end function;

    function floor_div(a, d : integer) return integer is
    begin
        if a >= 0 then return a / d; else return -((-a + d - 1) / d); end if;
    end function;

    function gray(r, g, bl : natural) return std_logic_vector is
    begin
        return std_logic_vector(to_unsigned(r, 8) & to_unsigned(g, 8) & to_unsigned(bl, 8));
    end function;
begin
    clk    <= not clk after CLK_PERIOD / 2 when not sim_end;
    pixclk <= not pixclk after PIX_PERIOD / 2 when not sim_end;
    vclk   <= not vclk after VCLK_PERIOD / 2 when not sim_end;

    watchdog : process
    begin
        wait until sim_end for 400 ms;
        assert sim_end report "FAIL: cam_hdmi_tb timed out (400 ms)" severity failure;
        wait;
    end process;

    dut : entity work.cam_nn
        generic map(
            CLK_HZ => CLK_HZ, I2C_HZ => 1_000_000, RESET_CYCLES => 100,
            POWERUP_CYCLES => 1000, SHUTTER => 480, X0 => X0, Y0 => Y0,
            BLOCK_LOG2 => 4, GEOM_PIXELS => NP, GEOM_LINES => NL, FRAC => 8,
            HDMI_I2C_HZ => 1_000_000, HDMI_POWERUP => 2000, HDMI_POLL => HDMI_POLL,
            HDMI_HOLDOFF => 50_000, PUBLISH_LOG2 => 12)
        port map(
            clk => clk, reset => rst,
            avs_address => avs_address, avs_read => avs_read, avs_write => avs_write,
            avs_writedata => avs_writedata, avs_readdata => avs_readdata,
            avm_address => avm_address, avm_read => avm_read, avm_write => avm_write,
            avm_writedata => avm_writedata, avm_readdata => nn_rdata,
            avm_waitrequest => '0', avm_readdatavalid => avm_rdv,
            d5m_pixclk => pixclk, d5m_d => data, d5m_fval => fval, d5m_lval => lval,
            d5m_xclkin => xclkin, d5m_reset_n => sens_reset_n, d5m_trigger => trigger,
            d5m_sclk => sclk, d5m_sdata => sdata,
            vclk => vclk, hdmi_d => hdmi_d, hdmi_de => hdmi_de, hdmi_hs => hdmi_hs,
            hdmi_vs => hdmi_vs, hdmi_scl => hdmi_scl, hdmi_sda => hdmi_sda,
            hdmi_int_n => hdmi_int_n);

    -- nn_core directly on the camera master (readLatency 1, no wait states)
    core : entity work.nn_core
        port map(clk => clk, reset => rst, avs_address => avm_address(13 downto 2),
                 avs_read => avm_read, avs_write => avm_write, avs_writedata => avm_writedata,
                 avs_readdata => nn_rdata);
    rdv : process(clk)
    begin
        if rising_edge(clk) then
            avm_rdv <= avm_read;
        end if;
    end process;

    sdata <= 'H';
    sensor_i2c : entity work.mt9p001_i2c_model
        port map(scl => sclk, sda => sdata, reset_n => sens_reset_n, regs => cam_regs);

    hdmi_sda   <= 'H';
    hdmi_int_n <= 'H';
    tx_i2c : entity work.adv7513_i2c_model
        port map(scl => hdmi_scl, sda => hdmi_sda, int_n => hdmi_int_n, hotplug => hotplug,
                 regs => adv);

    -- ---- Frame generator (outputs change on the rising PIXCLK edge) ----------
    gen : process
    begin
        loop
            wait on gen_req;
            wait until rising_edge(pixclk);
            fval <= '1';
            for i in 1 to HB loop wait until rising_edge(pixclk); end loop;
            for row in 0 to NL - 1 loop
                for col in 0 to NP - 1 loop
                    lval <= '1';
                    data <= std_logic_vector(to_unsigned(pixel(gen_img, col, row), 12));
                    wait until rising_edge(pixclk);
                end loop;
                lval <= '0';
                data <= (others => '0');
                for i in 1 to HB loop wait until rising_edge(pixclk); end loop;
            end loop;
            fval <= '0';
            for i in 1 to VB loop wait until rising_edge(pixclk); end loop;
            gen_ack <= not gen_ack;
        end loop;
    end process;

    -- ---- Video timing monitor (every frame) -----------------------------------
    timing : process(vclk)
        variable cyc       : integer := 0;
        variable hs_d      : std_logic := '1';
        variable vs_d      : std_logic := '1';
        variable de_d      : std_logic := '0';
        variable t_hs, t_vs, t_de : integer := -1;
        variable de_lines  : natural := 0;
        variable synced    : boolean := false;
        variable errs      : natural := 0;
        procedure fail(msg : string) is
        begin
            if errs < 10 then
                report "FAIL: video timing: " & msg & " (cycle " & integer'image(cyc) & ")" severity error;
            end if;
            errs := errs + 1;
        end procedure;
    begin
        if rising_edge(vclk) then
            if not mon_on then
                synced := false;
                t_hs := -1; t_vs := -1; t_de := -1;
            else
                cyc := cyc + 1;
                if hdmi_hs = '0' and hs_d = '1' then
                    if t_hs >= 0 and cyc - t_hs /= H_TOTAL then
                        fail("HSYNC period " & integer'image(cyc - t_hs));
                    end if;
                    if t_de > t_hs and t_hs >= 0 and cyc - t_de /= HS_START then
                        fail("DE start to HSYNC " & integer'image(cyc - t_de));
                    end if;
                    t_hs := cyc;
                end if;
                if hdmi_hs = '1' and hs_d = '0' and t_hs >= 0 and cyc - t_hs /= H_SYNC then
                    fail("HSYNC width " & integer'image(cyc - t_hs));
                end if;
                if hdmi_de = '1' and de_d = '0' then
                    if synced and de_lines = 0 and cyc - t_vs /= (V_TOTAL - VS_START) * H_TOTAL - HS_START then
                        fail("VSYNC to first active line " & integer'image(cyc - t_vs));
                    end if;
                    t_de := cyc;
                    de_lines := de_lines + 1;
                end if;
                if hdmi_de = '0' and de_d = '1' and t_de >= 0 and cyc - t_de /= H_ACTIVE then
                    fail("DE width " & integer'image(cyc - t_de));
                end if;
                if hdmi_vs = '0' and vs_d = '1' then
                    if not (hdmi_hs = '0' and hs_d = '1') then
                        fail("VSYNC edge not at the HSYNC leading edge");
                    end if;
                    if synced then
                        if cyc - t_vs /= H_TOTAL * V_TOTAL then
                            fail("VSYNC period " & integer'image(cyc - t_vs));
                        end if;
                        if de_lines /= V_ACTIVE then
                            fail("active lines " & integer'image(de_lines));
                        end if;
                        mon_frames <= mon_frames + 1;
                    end if;
                    synced   := true;
                    t_vs     := cyc;
                    de_lines := 0;
                end if;
                if hdmi_vs = '1' and vs_d = '0' and t_vs >= 0 then
                    if cyc - t_vs /= V_SYNC * H_TOTAL then
                        fail("VSYNC width " & integer'image(cyc - t_vs));
                    end if;
                    if not (hdmi_hs = '0' and hs_d = '1') then
                        fail("VSYNC end not at the HSYNC leading edge");
                    end if;
                end if;
            end if;
            hs_d := hdmi_hs;
            vs_d := hdmi_vs;
            de_d := hdmi_de;
            mon_errors <= errs;
        end if;
    end process;

    -- ---- Camera frame period, measured here: FVAL rising to rising, in clk cycles
    period : process
        variable t0 : time := 0 ns;
    begin
        wait until rising_edge(fval);
        if t0 > 0 ns then
            t_per <= (now - t0) / CLK_PERIOD;
        end if;
        t0 := now;
    end process;

    -- ---- Frame capture and screen model ----------------------------------------
    capture : process
        file     fp      : text;
        variable l       : line;
        variable errs    : natural;
        variable exp, got : std_logic_vector(23 downto 0);
        variable e_vals  : values_t;

        function digits(v : integer) return digits_t is
            variable d : digits_t;
            variable r : integer := v;
        begin
            for i in 0 to 9 loop
                d(i) := r mod 10;
                r := r / 10;
            end loop;
            return d;
        end function;

        -- cycles in units of 10 ns, as the hardware rounds them
        function t10(c : integer) return integer is
        begin
            return to_integer(to_10ns(to_unsigned(c, 30), CLK_HZ));
        end function;

        function text(v : value_t) return string is
            constant CH : string(1 to 30) := "0123456789-? ,/umsABDEFIKLMNRZ";
            variable t : string(1 to INFO_VCH);
        begin
            for i in 0 to INFO_VCH - 1 loop
                t(i + 1) := CH(v(i) + 1);
            end loop;
            return t;
        end function;

        impure function expected(x, y : natural) return std_logic_vector is
            variable inwin, netbox, bars : boolean;
            variable q, g, cx, cy, by, k, rr, p, len : integer;
            variable top : boolean;   -- winning score row
            variable iy, irow, irr, ich, icol : integer;
        begin
            if x >= PANEL_X then
                netbox := x >= NET_X and x < NET_X + NET_SIZE and y >= NET_Y and y < NET_Y + NET_SIZE;
                bars   := y >= BAR_Y and y < BAR_Y + 10 * BAR_PITCH;
                k  := 0;
                rr := 0;
                if bars then
                    by := y - BAR_Y;
                    k  := by / BAR_PITCH;
                    rr := by mod BAR_PITCH;
                end if;
                top := e_show and k = e_arg;
                if netbox then
                    if e_show then
                        p := gen_img(((y - NET_Y) / NET_SCALE) * 28 + (x - NET_X) / NET_SCALE);
                        return gray(p, p, p);
                    end if;
                    return C_BLACK;
                elsif x + 1 >= NET_X and x <= NET_X + NET_SIZE and y + 1 >= NET_Y and y <= NET_Y + NET_SIZE then
                    return C_FRAME;
                elsif x >= DIG_X and x < DIG_X + 5 * DIG_SCALE and y >= DIG_Y and y < DIG_Y + 7 * DIG_SCALE then
                    if e_show then
                        if glyph_bit(e_arg, (y - DIG_Y) / DIG_SCALE, (x - DIG_X) / DIG_SCALE) = '1' then
                            return C_TEXT;
                        end if;
                    elsif glyph_bit(GLYPH_DASH, (y - DIG_Y) / DIG_SCALE, (x - DIG_X) / DIG_SCALE) = '1' then
                        return C_OFF;
                    end if;
                    return C_PANEL;
                elsif bars and x >= LBL_X and x < LBL_X + 10 and rr >= LBL_DY and rr < LBL_DY + 14 and
                      glyph_bit(k, (rr - LBL_DY) / 2, (x - LBL_X) / 2) = '1' then
                    if top then return C_TEXT; else return C_LABEL; end if;
                elsif bars and e_show and x >= BAR_X and rr >= BAR_DY and rr < BAR_DY + BAR_H then
                    len := floor_div(e_scores(k), 2 ** BAR_SHIFT);
                    if len > BAR_LEN then len := BAR_LEN; end if;
                    if x - BAR_X < len then
                        if top then return C_ON; else return C_BAR; end if;
                    end if;
                    return C_PANEL;
                else
                    return C_PANEL;
                end if;
            end if;
            if x < INFO_W and y >= INFO_Y and y < INFO_Y + INFO_H then
                iy   := y - INFO_Y;
                irow := iy / INFO_PITCH;
                irr  := iy mod INFO_PITCH;
                if irow < 3 and x >= INFO_TX then
                    if irr >= INFO_LDY and irr < INFO_LDY + 7 then
                        ich  := (x - INFO_TX) / 6;
                        icol := (x - INFO_TX) mod 6;
                        if icol < 5 and ich < INFO_LCH and
                           glyph_bit(INFO_LABELS(irow)(ich), irr - INFO_LDY, icol) = '1' then
                            return C_LABEL;
                        end if;
                    elsif irr >= INFO_VDY and irr < INFO_VDY + 14 then
                        ich  := (x - INFO_TX) / 12;
                        icol := (x - INFO_TX) mod 12;
                        if icol < 10 and ich < INFO_VCH and
                           glyph_bit(e_vals(irow)(ich), (irr - INFO_VDY) / 2, icol / 2) = '1' then
                            return C_TEXT;
                        end if;
                    end if;
                end if;
                return C_PANEL;
            end if;
            inwin := x >= X0 and x < X0 + WIN and y >= Y0 and y < Y0 + WIN;
            if x + 2 >= X0 and x < X0 + WIN + 2 and y + 2 >= Y0 and y < Y0 + WIN + 2 and not inwin then
                if e_feed then return C_ON; else return C_OFF; end if;
            end if;
            q := (pixel(gen_img, 2 * (x / 2), 2 * (y / 2)) + pixel(gen_img, 2 * (x / 2) + 1, 2 * (y / 2))
                  + pixel(gen_img, 2 * (x / 2), 2 * (y / 2) + 1)
                  + pixel(gen_img, 2 * (x / 2) + 1, 2 * (y / 2) + 1)) / 16;
            g := floor_div((q - e_base) * e_m, 256);
            if g < 0 then g := 0; elsif g > 255 then g := 255; end if;
            if not inwin then g := g / 2; end if;
            return gray(g, g, g);
        end function;
    begin
        loop
            wait on cap_req;
            errs := 0;
            e_vals(0) := fmt_time(digits(t10(e_cyc)), e_cyc = 0, 2, G_MU);
            e_vals(1) := fmt_time(digits(t10(e_per)), e_per = 0, 5, G_SM);
            if e_cyc = 0 or e_per = 0 then
                e_vals(2) := fmt_count(digits(0), true);
            else
                e_vals(2) := fmt_count(digits(e_per / e_cyc), false);
            end if;
            report "info box: """ & text(e_vals(0)) & """ """ & text(e_vals(1)) & """ """
                & text(e_vals(2)) & """ (cycles " & integer'image(e_cyc) & ", period "
                & integer'image(e_per) & ")" severity note;
            if cap_ppm then
                file_open(fp, PPM, write_mode);
                write(l, string'("P3")); writeline(fp, l);
                write(l, integer'image(H_ACTIVE) & " " & integer'image(V_ACTIVE)); writeline(fp, l);
                write(l, string'("255")); writeline(fp, l);
            end if;
            wait until rising_edge(vclk) and hdmi_vs = '0';     -- in VSYNC
            for y in 0 to V_ACTIVE - 1 loop
                wait until rising_edge(vclk) and hdmi_de = '1';
                for x in 0 to H_ACTIVE - 1 loop
                    if hdmi_de /= '1' then
                        errs := errs + 1;
                    end if;
                    got := hdmi_d;
                    exp := expected(x, y);
                    if got /= exp then
                        if errs < 12 then
                            report "FAIL: pixel (" & integer'image(x) & "," & integer'image(y) & ") = 0x"
                                & to_hstring(got) & ", expected 0x" & to_hstring(exp) severity error;
                        end if;
                        errs := errs + 1;
                    end if;
                    if cap_ppm then
                        write(l, integer'image(to_integer(unsigned(got(23 downto 16)))) & " "
                              & integer'image(to_integer(unsigned(got(15 downto 8)))) & " "
                              & integer'image(to_integer(unsigned(got(7 downto 0)))) & " ");
                    end if;
                    if x < H_ACTIVE - 1 then
                        wait until rising_edge(vclk);
                    end if;
                end loop;
                if cap_ppm then
                    writeline(fp, l);
                end if;
            end loop;
            if cap_ppm then
                file_close(fp);
            end if;
            cap_errors <= errs;
            cap_ack <= not cap_ack;
        end loop;
    end process;

    -- ---- Checker ------------------------------------------------------------
    check : process
        type gin_t is array (1 to 32, 0 to 783) of integer;
        type gout_t is array (1 to 32, 0 to 9) of integer;
        type gam_t is array (1 to 32) of integer;
        type inv_t is array (0 to 1023) of integer;

        variable errors : natural := 0;
        variable g_in   : gin_t;
        variable g_out  : gout_t;
        variable g_am   : gam_t;
        variable n_vec  : natural := 0;
        variable inv    : inv_t := (others => -1);
        variable d      : word_t;
        variable kk     : natural := 0;
        variable img    : img_t;
        variable ok     : boolean;
        variable q, pmin, pmax, hi, lo, r : integer;
        variable v0, v1 : integer;
        variable g_cycles : integer := 0;
        variable img2   : img_t;
        variable fb_err : natural := 0;
        variable qs     : integer;

        procedure expect(cond : boolean; msg : string) is
        begin
            if not cond then
                report "FAIL: " & msg severity error;
                errors := errors + 1;
            end if;
        end procedure;

        procedure cam_wr(addr : natural; val : word_t) is
        begin
            avs_address   <= std_logic_vector(to_unsigned(addr / 4, 9));
            avs_writedata <= val;
            avs_write     <= '1';
            wait until rising_edge(clk);
            avs_write <= '0';
        end procedure;

        procedure cam_rd(addr : natural; val : out word_t) is
        begin
            avs_address <= std_logic_vector(to_unsigned(addr / 4, 9));
            avs_read    <= '1';
            wait until rising_edge(clk);
            avs_read <= '0';
            wait until rising_edge(clk);
            val := avs_readdata;
        end procedure;

        procedure wait_status(bitn : natural; what : string) is
            variable w : word_t;
        begin
            for t in 1 to 5000 loop
                cam_rd(R_STATUS, w);
                exit when w(bitn) = '1';
                wait for 1 us;
            end loop;
            expect(w(bitn) = '1', what & ": STATUS = 0x" & to_hstring(w));
        end procedure;

        procedure hdmi_i2c(rd : boolean; reg, val : natural; res : out word_t) is
            variable w : word_t := (others => '0');
        begin
            if rd then w(31) := '1'; end if;
            w(15 downto 8) := std_logic_vector(to_unsigned(reg, 8));
            w(7 downto 0)  := std_logic_vector(to_unsigned(val, 8));
            cam_wr(R_HDMI_I2C, w);
            wait until rising_edge(clk);
            for t in 1 to 1000 loop
                cam_rd(R_HDMI_I2C, w);
                exit when w(31) = '0';
                wait for 1 us;
            end loop;
            expect(w(31) = '0', "HDMI_I2C request did not finish");
            res := w;
        end procedure;

        procedure capture_frame(what : string) is
        begin
            cap_req <= not cap_req;
            wait on cap_ack;
            expect(cap_errors = 0, what & ": " & integer'image(cap_errors) & " pixels differ");
        end procedure;

        procedure skip_spaces(l : inout line) is
            variable c : character;
        begin
            while l'length > 0 and (l(l'left) = ' ' or l(l'left) = HT) loop
                read(l, c);
            end loop;
        end procedure;

        procedure load_golden is
            file f      : text open read_mode is GOLDEN;
            variable l  : line;
            variable s3 : string(1 to 3);
            variable s6 : string(1 to 6);
            variable x  : integer;
        begin
            while not endfile(f) loop
                readline(f, l);
                if l'length > 7 and l(l'left to l'left + 6) = "cycles " then
                    read(l, s6);
                    read(l, x);
                    g_cycles := x;
                elsif l'length > 3 and l(l'left to l'left + 2) = "in " then
                    exit when n_vec = 32;
                    n_vec := n_vec + 1;
                    read(l, s3);
                    for i in 0 to 783 loop
                        read(l, x);
                        g_in(n_vec, i) := x;
                    end loop;
                elsif l'length > 4 and l(l'left to l'left + 3) = "out " then
                    read(l, s3);
                    for o in 0 to 9 loop
                        read(l, x);
                        g_out(n_vec, o) := x;
                    end loop;
                    skip_spaces(l);
                    read(l, s6);
                    read(l, x);
                    g_am(n_vec) := x;
                end if;
            end loop;
        end procedure;
    begin
        for p in 0 to 255 loop
            q := (256 * (10000 * p + 25245) + 1262250) / 2524500;
            inv(q) := p;
        end loop;
        load_golden;
        -- an MNIST vector with both paper (0) and full ink (255): auto levels give v = p
        for k in 1 to n_vec loop
            ok := true;
            pmin := 255;
            pmax := 0;
            for i in 0 to 783 loop
                if g_in(k, i) < 0 or g_in(k, i) > 1023 then
                    ok := false;
                elsif inv(g_in(k, i)) < 0 then
                    ok := false;
                else
                    if inv(g_in(k, i)) < pmin then pmin := inv(g_in(k, i)); end if;
                    if inv(g_in(k, i)) > pmax then pmax := inv(g_in(k, i)); end if;
                end if;
            end loop;
            if ok and pmin = 0 and pmax = 255 then
                kk := k;
                exit;
            end if;
        end loop;
        expect(kk > 0, "no MNIST image with 0 and 255 in " & GOLDEN);
        for i in 0 to 783 loop
            img(i) := inv(g_in(kk, i));
        end loop;

        wait for 10 * CLK_PERIOD;
        wait until rising_edge(clk);
        rst <= '0';
        wait for 2 us;
        mon_on <= true;

        -- ADV7513 setup
        wait_status(10, "ADV7513 setup");
        cam_rd(R_STATUS, d);
        expect(d(11) = '1' and d(12) = '0', "TX_ID_OK / TX_NACK: STATUS = 0x" & to_hstring(d));
        expect(adv(16#D6#) = x"C0" and adv(16#41#) = x"10" and adv(16#98#) = x"03"
               and adv(16#9A#) = x"E0" and adv(16#9D#) = x"61" and adv(16#E0#) = x"D0",
               "ADV7513 power/fixed registers");
        expect(adv(16#15#) = x"20" and adv(16#16#) = x"30" and adv(16#18#) = x"46"
               and adv(16#AF#) = x"16" and adv(16#BA#) = x"60" and adv(16#55#) = x"12"
               and adv(16#56#) = x"18", "ADV7513 video format registers");
        expect(adv(16#94#) = x"C0" and adv(16#96#) = x"00" and hdmi_int_n /= '0',
               "ADV7513 interrupts not set up / INT still low");
        hdmi_i2c(true, 16#F6#, 0, d);
        expect(d(16) = '0' and d(7 downto 0) = x"11", "HDMI_I2C read 0xF6 = 0x" & to_hstring(d));
        hdmi_i2c(false, 16#3C#, 16#01#, d);
        expect(adv(16#3C#) = x"01" and d(16) = '0', "HDMI_I2C write 0x3C");
        wait for 4 ms;                                       -- > one status poll
        cam_rd(R_HDMI_INFO, d);
        expect(d(7 downto 0) = x"01" and d(15 downto 8) = x"60" and d(23 downto 16) = x"10",
               "HDMI_INFO = 0x" & to_hstring(d) & " (want 1 setup, 0x42 = 0x60, 0x41 = 0x10)");
        cam_rd(R_STATUS, d);
        expect(d(13) = '1' and d(14) = '1', "HPD / MONITOR status bits: STATUS = 0x" & to_hstring(d));

        -- Sensor, then one classified camera frame (auto levels)
        wait_status(0, "sensor setup");
        cam_wr(R_CTRL, x"00000001");                         -- FEED
        gen_img <= img;
        gen_req <= not gen_req;
        wait on gen_ack;
        for t in 1 to 2000 loop
            cam_rd(R_SEQ, d);
            exit when unsigned(d) = 1;
            wait for 1 us;
        end loop;
        expect(unsigned(d) = 1, "frame not classified: SEQ = " & integer'image(to_integer(unsigned(d))));
        cam_rd(R_RESULT, d);
        expect(to_integer(unsigned(d(15 downto 0))) = g_am(kk), "RESULT argmax");
        for w in 0 to 4 loop
            cam_rd(R_IMAGE + 4 * (196 + w), d);
            v0 := to_integer(signed(d(15 downto 0)));
            v1 := to_integer(signed(d(31 downto 16)));
            expect(v0 = g_out(kk, 2 * w) and v1 = g_out(kk, 2 * w + 1),
                   "score word " & integer'image(196 + w) & " = 0x" & to_hstring(d));
        end loop;
        cam_rd(R_IMAGE + 4 * 201, d);
        expect(d(31) = '1' and to_integer(unsigned(d(15 downto 0))) = g_am(kk),
               "result word 201 = 0x" & to_hstring(d));

        -- A second frame (the same image): the info box gets a frame period
        gen_req <= not gen_req;
        wait on gen_ack;
        for t in 1 to 2000 loop
            cam_rd(R_SEQ, d);
            exit when unsigned(d) = 2;
            wait for 1 us;
        end loop;
        expect(unsigned(d) = 2, "second frame not classified: SEQ = " & integer'image(to_integer(unsigned(d))));
        expect(g_cycles > 0, "no cycles line in " & GOLDEN);
        cam_rd(R_NN_CYCLES, d);
        expect(to_integer(unsigned(d)) = g_cycles, "NN_CYCLES = " & integer'image(to_integer(unsigned(d)))
               & ", golden.txt: " & integer'image(g_cycles));
        e_cyc <= to_integer(unsigned(d));
        -- FRAME_TIME counts frame ends in clk, the FVAL rises here: equal up to the
        -- synchroniser jitter of a few cycles
        cam_rd(R_FRAME_TIME, d);
        expect(t_per > 0 and abs (to_integer(unsigned(d)) - t_per) <= 4,
               "FRAME_TIME = " & integer'image(to_integer(unsigned(d))) & ", FVAL period "
               & integer'image(t_per) & " clk cycles");
        e_per <= to_integer(unsigned(d));

        -- Screen model: levels of that frame (as cam_nn_feeder, in buffer units)
        pmin := 255;
        pmax := 0;
        for i in 0 to 783 loop
            if img(i) < pmin then pmin := img(i); end if;
            if img(i) > pmax then pmax := img(i); end if;
        end loop;
        hi := B * B * (4000 - 15 * pmin);
        lo := B * B * (4000 - 15 * pmax);
        r  := hi - lo;
        if r < MIN_RANGE_DEF then r := MIN_RANGE_DEF; end if;
        e_base <= floor_div(hi - r, 4 * B * B);
        if 255 * 2 ** 18 / r > 2 ** 20 - 1 then e_m <= 2 ** 20 - 1; else e_m <= 255 * 2 ** 18 / r; end if;
        e_feed <= true;
        e_show <= true;
        e_arg  <= g_am(kk);
        for o in 0 to 9 loop
            e_scores(o) <= g_out(kk, o);
        end loop;
        cap_ppm <= true;
        wait for 100 us;                                     -- display state published
        wait until rising_edge(vclk) and hdmi_vs = '0';      -- taken over at the next blanking
        wait until rising_edge(vclk) and hdmi_vs = '1';
        capture_frame("FEED on, auto levels (vector " & integer'image(kk) & ")");

        -- FEED off, linear preview
        cam_wr(R_CTRL, x"00000004");                         -- RAW
        e_feed  <= false;
        e_show  <= false;
        e_base  <= 0;
        e_m     <= 64;
        cap_ppm <= false;
        wait for 100 us;
        wait until rising_edge(vclk) and hdmi_vs = '0';
        wait until rising_edge(vclk) and hdmi_vs = '1';
        capture_frame("FEED off, RAW");

        -- GRAB: keep the next frame (the inverted image), then send the first image again
        for i in 0 to 783 loop
            img2(i) := 255 - img(i);
        end loop;
        cam_wr(R_GRAB, x"00000001");
        cam_rd(R_GRAB, d);
        expect(d(1 downto 0) = "01", "GRAB before the frame = 0x" & to_hstring(d));
        wait for 1 us;                                       -- FREEZE reaches PIXCLK (the HPS is slower)
        gen_img <= img2;
        gen_req <= not gen_req;
        wait on gen_ack;
        wait for 1 us;
        cam_rd(R_GRAB, d);
        expect(d(1 downto 0) = "11", "GRAB after the frame = 0x" & to_hstring(d));
        gen_img <= img;
        gen_req <= not gen_req;
        wait on gen_ack;
        cam_rd(R_FB_DATA, d);
        expect(d(31) = '1', "FB_DATA not READY before the first read");
        for a in 0 to 76800 / 3 loop                         -- the last read: one word, two beyond
            cam_wr(R_FB_ADDR, std_logic_vector(to_unsigned(3 * a, 32)));
            for t in 1 to 100 loop
                cam_rd(R_FB_DATA, d);
                exit when d(31) = '1';
            end loop;
            for k in 0 to 2 loop
                if 3 * a + k < 76800 then
                    qs := (pixel(img2, 2 * ((3 * a + k) mod 320),     2 * ((3 * a + k) / 320))
                         + pixel(img2, 2 * ((3 * a + k) mod 320) + 1, 2 * ((3 * a + k) / 320))
                         + pixel(img2, 2 * ((3 * a + k) mod 320),     2 * ((3 * a + k) / 320) + 1)
                         + pixel(img2, 2 * ((3 * a + k) mod 320) + 1, 2 * ((3 * a + k) / 320) + 1)) / 16;
                else
                    qs := 0;
                end if;
                if d(31) /= '1' or to_integer(unsigned(d(10 * k + 9 downto 10 * k))) /= qs then
                    if fb_err < 5 then
                        report "FB word " & integer'image(3 * a + k) & " = "
                            & integer'image(to_integer(unsigned(d(10 * k + 9 downto 10 * k))))
                            & ", want " & integer'image(qs) & " (FB_DATA 0x" & to_hstring(d) & ")"
                            severity error;
                    end if;
                    fb_err := fb_err + 1;
                end if;
            end loop;
        end loop;
        expect(fb_err = 0, integer'image(fb_err) & " preview buffer words wrong");
        cam_wr(R_GRAB, x"00000000");
        wait for 1 us;
        cam_rd(R_GRAB, d);
        expect(d(1 downto 0) = "00", "GRAB after release = 0x" & to_hstring(d));

        -- Hot plug: the transmitter resets its registers and raises INT
        hotplug <= '1';
        wait for 1 us;
        hotplug <= '0';
        expect(hdmi_int_n = '0', "model INT not asserted after hot plug");
        for t in 1 to 3000 loop
            cam_rd(R_HDMI_INFO, d);
            exit when d(7 downto 0) = x"02" and hdmi_int_n /= '0';
            wait for 1 us;
        end loop;
        expect(d(7 downto 0) = x"02", "no setup after hot plug: HDMI_INFO = 0x" & to_hstring(d));
        expect(adv(16#41#) = x"10" and adv(16#D6#) = x"C0" and adv(16#AF#) = x"16"
               and hdmi_int_n /= '0', "ADV7513 not set up again after hot plug");

        cam_rd(R_VFRAMES, d);
        expect(to_integer(unsigned(d)) >= 3, "VIDEO_FRAMES = " & integer'image(to_integer(unsigned(d))));
        expect(mon_frames >= 3, "only " & integer'image(mon_frames) & " complete video frames checked");
        expect(mon_errors = 0, integer'image(mon_errors) & " video timing errors");

        if errors = 0 then
            report "PASS: cam_hdmi_tb (ADV7513 setup, " & integer'image(mon_frames)
                & " video frames, 2 screens pixel-exact, vector " & integer'image(kk)
                & ", GRAB 76,800 words)" severity note;
        else
            report "cam_hdmi_tb: " & integer'image(errors) & " check(s) failed" severity error;
        end if;
        sim_end <= true;
        wait;
    end process;
end architecture sim;
