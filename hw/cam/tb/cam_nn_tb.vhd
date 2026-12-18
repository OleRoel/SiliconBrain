-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- End-to-end testbench for the camera pipeline (phases 2 + 3): cam_nn with
-- the MT9P001 I2C model and a frame generator, connected to the real
-- Clash-generated nn_core (build/vhdl/NNCore.topEntity, 'make vhdl') through
-- an interconnect model with random wait states and extra read latency.
--
-- Frames are synthesised from the MNIST images in golden.txt: every sample
-- of block (bx, by) is 4000 - 15 p(bx, by) plus a Bayer pattern that cancels
-- in the block sum, and pixels outside the 28B x 28B window get unrelated
-- values. With BLACK/WHITE at the sums for p = 255 / p = 0 (or auto levels
-- on an image that contains both), the stretched image must reproduce p
-- exactly, so the network inputs equal the golden inputs and nn_core's
-- outputs must match golden.txt bit for bit.
--
-- CENTER, THRESHOLD and SCALE are checked against reference models of the
-- feeder (scale_img mirrors sw/include/cam_scale.h).
--
-- BLOCK_LOG2 = 1: 64x60 frames with 2x2 blocks (fast); 4: the real 640x480
-- geometry with 16x16 blocks. Run: hw/cam/sim/run_sim.sh
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.mt9p001_model_pkg.all;

entity cam_nn_tb is
    generic(
        GOLDEN     : string   := "../../../nn/generated/golden.txt";
        BLOCK_LOG2 : positive := 1;
        N_IMAGES   : positive := 4;       -- golden MNIST images with manual levels
        CLK_HZ     : positive := 100_000_000;
        QUICK      : boolean  := false    -- skip feed-off, short-line, blank and REINIT checks
    );
end entity cam_nn_tb;

architecture sim of cam_nn_tb is
    function sel(c : boolean; a, b : natural) return natural is
    begin
        if c then return a; else return b; end if;
    end function;

    constant CLK_PERIOD : time := 1 sec / CLK_HZ;
    -- sensor PLL for 75 MHz: XCLKIN / 2 * M / 4, XCLKIN = clk / 4 (100 MHz) or clk / 6 (120 MHz)
    constant PLL1 : natural := 256 * sel(CLK_HZ > 100_000_000, 30, 24) + 1;
    constant PIX_PERIOD : time := 13.4 ns;    -- ~75 MHz, phase drifts against clk
    constant VCLK_PERIOD : time := 39.683 ns; -- 25.2 MHz video clock (HDMI not checked here)
    constant FULL    : boolean  := BLOCK_LOG2 = 4;
    constant B       : positive := 2 ** BLOCK_LOG2;
    constant WIN     : positive := 28 * B;
    constant NP      : positive := sel(FULL, 640, WIN + 8);
    constant NL      : positive := sel(FULL, 480, WIN + 4);
    constant X0      : natural  := sel(FULL, 96, 3);
    constant Y0      : natural  := sel(FULL, 16, 2);
    constant HB      : positive := sel(FULL, 32, 16);
    constant VB      : positive := 3 * (NP + HB);
    constant SHUTTER : natural  := 480;
    constant WHITE   : natural  := B * B * 4000;          -- block sum for p = 0
    constant BLACK   : natural  := B * B * (4000 - 15 * 255);
    constant EXTRA   : positive := 3;                     -- extra read latency stages

    -- camera block register offsets (bytes)
    constant R_ID     : natural := 16#000#;
    constant R_CTRL   : natural := 16#004#;
    constant R_STATUS : natural := 16#008#;
    constant R_CHIP   : natural := 16#00C#;
    constant R_I2C    : natural := 16#010#;
    constant R_GEOM   : natural := 16#014#;
    constant R_FRAMES : natural := 16#018#;
    constant R_SMIN   : natural := 16#020#;
    constant R_SMAX   : natural := 16#024#;
    constant R_BLACK  : natural := 16#028#;
    constant R_WHITE  : natural := 16#02C#;
    constant R_SEQ    : natural := 16#034#;
    constant R_RESULT : natural := 16#038#;
    constant R_COUNT  : natural := 16#03C#;
    constant R_THRESH : natural := 16#04C#;
    constant R_MINDIG : natural := 16#050#;
    constant R_FIDX   : natural := 16#054#;
    constant R_FGAIN  : natural := 16#058#;
    constant R_MARGIN : natural := 16#05C#;
    constant R_DIGITS : natural := 16#060#;
    constant R_IMAGE  : natural := 16#400#;

    type img_t is array (0 to 783) of natural range 0 to 255;
    subtype word_t is std_logic_vector(31 downto 0);

    signal clk      : std_logic := '0';
    signal pixclk   : std_logic := '0';
    signal vclk     : std_logic := '0';
    signal rst      : std_logic := '1';
    signal sim_end  : boolean := false;

    -- HDMI pins (no transmitter model: its setup just gets NACKs)
    signal hdmi_d   : std_logic_vector(23 downto 0);
    signal hdmi_de, hdmi_hs, hdmi_vs, hdmi_scl : std_logic;
    signal hdmi_sda : std_logic;

    -- HPS side of cam_nn
    signal avs_address  : std_logic_vector(8 downto 0) := (others => '0');
    signal avs_read     : std_logic := '0';
    signal avs_write    : std_logic := '0';
    signal avs_writedata: word_t := (others => '0');
    signal avs_readdata : word_t;

    -- cam_nn master and the interconnect model
    signal avm_address  : std_logic_vector(13 downto 0);
    signal avm_read     : std_logic;
    signal avm_write    : std_logic;
    signal avm_writedata: word_t;
    signal avm_readdata : word_t := (others => '0');
    signal avm_rdv      : std_logic := '0';
    signal cam_wait     : std_logic;
    signal stall        : std_logic := '0';
    signal lfsr         : std_logic_vector(15 downto 0) := x"ACE1";
    signal rv1          : std_logic := '0';
    type dl_d_t is array (0 to EXTRA - 1) of word_t;
    signal dl_v         : std_logic_vector(EXTRA - 1 downto 0) := (others => '0');
    signal dl_d         : dl_d_t := (others => (others => '0'));

    -- nn_core slave, shared with the testbench (tb_own = '1')
    signal nn_addr      : std_logic_vector(11 downto 0);
    signal nn_read      : std_logic;
    signal nn_write     : std_logic;
    signal nn_wdata     : word_t;
    signal nn_rdata     : word_t;
    signal tb_own       : std_logic := '0';
    signal tb_addr      : std_logic_vector(11 downto 0) := (others => '0');
    signal tb_rd        : std_logic := '0';
    signal tb_wr        : std_logic := '0';
    signal tb_wdata     : word_t := (others => '0');

    -- camera pins
    signal fval, lval   : std_logic := '0';
    signal data         : std_logic_vector(11 downto 0) := (others => '0');
    signal xclkin, sens_reset_n, trigger, sclk : std_logic;
    signal sdata        : std_logic;
    signal regs         : regfile_t;

    -- frame generator handshake
    signal gen_req      : boolean := false;
    signal gen_ack      : boolean := false;
    signal gen_img      : img_t := (others => 0);
    signal gen_short    : boolean := false;
begin
    clk    <= not clk after CLK_PERIOD / 2 when not sim_end;
    pixclk <= not pixclk after PIX_PERIOD / 2 when not sim_end;
    vclk   <= not vclk after VCLK_PERIOD / 2 when not sim_end;
    hdmi_sda <= 'H';

    dut : entity work.cam_nn
        generic map(
            CLK_HZ => CLK_HZ, I2C_HZ => 1_000_000, RESET_CYCLES => 100,
            POWERUP_CYCLES => 1000, SHUTTER => SHUTTER, X0 => X0, Y0 => Y0,
            BLOCK_LOG2 => BLOCK_LOG2, GEOM_PIXELS => NP, GEOM_LINES => NL, FRAC => 8)
        port map(
            clk => clk, reset => rst,
            avs_address => avs_address, avs_read => avs_read, avs_write => avs_write,
            avs_writedata => avs_writedata, avs_readdata => avs_readdata,
            avm_address => avm_address, avm_read => avm_read, avm_write => avm_write,
            avm_writedata => avm_writedata, avm_readdata => avm_readdata,
            avm_waitrequest => cam_wait, avm_readdatavalid => avm_rdv,
            d5m_pixclk => pixclk, d5m_d => data, d5m_fval => fval, d5m_lval => lval,
            d5m_xclkin => xclkin, d5m_reset_n => sens_reset_n, d5m_trigger => trigger,
            d5m_sclk => sclk, d5m_sdata => sdata,
            vclk => vclk, hdmi_d => hdmi_d, hdmi_de => hdmi_de, hdmi_hs => hdmi_hs,
            hdmi_vs => hdmi_vs, hdmi_scl => hdmi_scl, hdmi_sda => hdmi_sda, hdmi_int_n => '1');

    sdata <= 'H';
    sensor_i2c : entity work.mt9p001_i2c_model
        port map(scl => sclk, sda => sdata, reset_n => sens_reset_n, regs => regs);

    core : entity work.nn_core
        port map(clk => clk, reset => rst, avs_address => nn_addr, avs_read => nn_read,
                 avs_write => nn_write, avs_writedata => nn_wdata, avs_readdata => nn_rdata);

    -- ---- Interconnect model ---------------------------------------------------
    -- Random wait states for the camera master; the testbench can take over
    -- the nn_core port (the camera master then waits). nn_core answers one
    -- cycle after a read; EXTRA more stages delay readdatavalid.
    cam_wait <= tb_own or stall;
    nn_addr  <= tb_addr  when tb_own = '1' else avm_address(13 downto 2);
    nn_read  <= tb_rd    when tb_own = '1' else avm_read and not stall;
    nn_write <= tb_wr    when tb_own = '1' else avm_write and not stall;
    nn_wdata <= tb_wdata when tb_own = '1' else avm_writedata;

    bus_model : process(clk)
    begin
        if rising_edge(clk) then
            lfsr  <= lfsr(14 downto 0) & (lfsr(15) xor lfsr(13) xor lfsr(12) xor lfsr(10));
            stall <= lfsr(3) and lfsr(7);                       -- ~25 % wait states
            rv1   <= avm_read and not cam_wait;
            dl_v(0) <= rv1;
            dl_d(0) <= nn_rdata;
            for k in 1 to EXTRA - 1 loop
                dl_v(k) <= dl_v(k - 1);
                dl_d(k) <= dl_d(k - 1);
            end loop;
        end if;
    end process;
    avm_rdv      <= dl_v(EXTRA - 1);
    avm_readdata <= dl_d(EXTRA - 1);

    -- Avalon-MM master rules: hold a command until it is taken, one read in flight.
    protocol : process(clk)
        variable pend        : boolean := false;
        variable p_rd, p_wr  : std_logic;
        variable p_addr      : std_logic_vector(13 downto 0);
        variable p_data      : word_t;
        variable outstanding : integer := 0;
    begin
        if rising_edge(clk) and rst = '0' then
            if pend then
                assert avm_read = p_rd and avm_write = p_wr and avm_address = p_addr
                       and (p_wr = '0' or avm_writedata = p_data)
                    report "FAIL: camera master changed a command under waitrequest" severity error;
            end if;
            pend := (avm_read = '1' or avm_write = '1') and cam_wait = '1';
            p_rd := avm_read; p_wr := avm_write; p_addr := avm_address; p_data := avm_writedata;
            assert not (avm_read = '1' and avm_write = '1')
                report "FAIL: camera master read and write at once" severity error;
            if avm_read = '1' and cam_wait = '0' then
                outstanding := outstanding + 1;
            end if;
            if avm_rdv = '1' then
                outstanding := outstanding - 1;
            end if;
            assert outstanding >= 0 and outstanding <= 1
                report "FAIL: camera master has " & integer'image(outstanding) & " reads in flight"
                severity error;
        end if;
    end process;

    -- ---- Frame generator (outputs change on the rising PIXCLK edge) ----------
    gen : process
        impure function pixel(col, row : natural) return natural is
            variable p, v : integer;
        begin
            if col >= X0 and col < X0 + WIN and row >= Y0 and row < Y0 + WIN then
                p := gen_img(((row - Y0) / B) * 28 + (col - X0) / B);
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
        variable len : natural;
    begin
        loop
            wait on gen_req;
            wait until rising_edge(pixclk);
            fval <= '1';
            for i in 1 to HB loop wait until rising_edge(pixclk); end loop;
            for row in 0 to NL - 1 loop
                len := NP;
                if gen_short and row = Y0 + 5 then
                    len := X0 + WIN - 3;           -- window line too short: frame is dropped
                end if;
                for col in 0 to len - 1 loop
                    lval <= '1';
                    data <= std_logic_vector(to_unsigned(pixel(col, row), 12));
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

    -- ---- Checker ----------------------------------------------------------------
    check : process
        type gin_t is array (1 to 32, 0 to 783) of integer;
        type gout_t is array (1 to 32, 0 to 9) of integer;
        type gam_t is array (1 to 32) of integer;
        type list_t is array (0 to 31) of natural;
        type inv_t is array (0 to 1023) of integer;

        variable errors  : natural := 0;
        variable g_in    : gin_t;
        variable g_out   : gout_t;
        variable g_am    : gam_t;
        variable n_vec   : natural := 0;
        variable mnist   : list_t;        -- golden vectors that are MNIST images
        variable n_mnist : natural := 0;
        variable inv     : inv_t := (others => -1);
        variable d       : word_t;
        variable d2      : word_t;
        variable seq     : natural := 0;
        variable fed     : natural := 0;
        variable good    : natural;
        variable ok      : boolean;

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

        procedure cam_rdn(addr : natural; val : out natural) is
            variable w : word_t;
        begin
            cam_rd(addr, w);
            val := to_integer(unsigned(w(30 downto 0)));
        end procedure;

        procedure nn_rd(addr : natural; val : out word_t) is
        begin
            tb_addr <= std_logic_vector(to_unsigned(addr / 4, 12));
            tb_rd   <= '1';
            wait until rising_edge(clk);
            tb_rd <= '0';
            wait until rising_edge(clk);
            val := nn_rdata;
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
                if l'length > 3 and l(l'left to l'left + 2) = "in " then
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

        -- golden vector k as 8-bit pixels (requires an MNIST vector)
        procedure golden_img(k : natural; img : out img_t) is
        begin
            for i in 0 to 783 loop
                img(i) := inv(g_in(k, i));
            end loop;
        end procedure;

        -- block sums of the darkest / brightest block of an image
        function sum_of(p : natural) return natural is
        begin
            return B * B * (4000 - 15 * p);
        end function;
        function img_max(img : img_t) return natural is
            variable m : natural := 0;
        begin
            for i in img'range loop
                if img(i) > m then m := img(i); end if;
            end loop;
            return m;
        end function;
        function img_min(img : img_t) return natural is
            variable m : natural := 255;
        begin
            for i in img'range loop
                if img(i) < m then m := img(i); end if;
            end loop;
            return m;
        end function;

        procedure run_frame(img : img_t; short : boolean) is
        begin
            gen_img   <= img;
            gen_short <= short;
            gen_req   <= not gen_req;
            wait on gen_ack;
            wait until rising_edge(clk);
        end procedure;

        procedure wait_seq(target : natural; ok : out boolean) is
            variable n : natural;
        begin
            for t in 1 to 20000 loop                 -- up to 20 ms
                cam_rdn(R_SEQ, n);
                if n >= target then
                    ok := true;
                    return;
                end if;
                wait for 1 us;
            end loop;
            ok := false;
        end procedure;

        -- Image copy and network result of the last classified frame.
        procedure check_result(img : img_t; k : natural; what : string) is
            variable m1, m2 : integer;
            variable uexp  : std_logic;
            variable w, r  : word_t;
            variable got   : natural;
            variable bad   : natural := 0;
            variable nbuf  : natural;
            variable y     : integer;
        begin
            for i in 0 to 195 loop
                cam_rd(R_IMAGE + 4 * i, w);
                for b in 0 to 3 loop
                    got := to_integer(unsigned(w(8 * b + 7 downto 8 * b)));
                    if got /= img(4 * i + b) then
                        if bad < 5 then
                            report what & ": pixel " & integer'image(4 * i + b) & " = "
                                & integer'image(got) & ", expected " & integer'image(img(4 * i + b))
                                severity error;
                        end if;
                        bad := bad + 1;
                    end if;
                end loop;
            end loop;
            expect(bad = 0, what & ": " & integer'image(bad) & " image pixels differ");
            if k = 0 then
                return;
            end if;
            cam_rd(R_RESULT, r);
            nbuf := 0;
            if r(16) = '1' then nbuf := 1; end if;
            expect(to_integer(unsigned(r(15 downto 0))) = g_am(k),
                   what & ": argmax " & integer'image(to_integer(unsigned(r(15 downto 0))))
                   & ", golden " & integer'image(g_am(k)));
            -- scores and result word in the camera block's image copy
            for wsc in 0 to 4 loop
                cam_rd(R_IMAGE + 4 * (196 + wsc), w);
                expect(to_integer(signed(w(15 downto 0))) = g_out(k, 2 * wsc) and
                       to_integer(signed(w(31 downto 16))) = g_out(k, 2 * wsc + 1),
                       what & ": score word " & integer'image(196 + wsc) & " = 0x" & to_hstring(w));
            end loop;
            cam_rd(R_IMAGE + 4 * 201, w);
            expect(w(31) = '1' and w(16) = r(16) and w(15 downto 0) = r(15 downto 0),
                   what & ": result word 201 = 0x" & to_hstring(w));
            -- a golden digit is a digit (RESULT.NO_DIGIT and word 201 bit 30 clear)
            expect(r(17) = '0' and w(30) = '0', what & ": flagged as no digit (RESULT 0x" & to_hstring(r) & ")");
            -- unsure (feeder 3a): best golden output less than MIN_MARGIN (640) ahead of the second
            m1 := g_out(k, 0);
            m2 := -32768;
            for o in 1 to 9 loop
                if g_out(k, o) > m1 then
                    m2 := m1;
                    m1 := g_out(k, o);
                elsif g_out(k, o) > m2 then
                    m2 := g_out(k, o);
                end if;
            end loop;
            if m1 - m2 < 640 then uexp := '1'; else uexp := '0'; end if;
            expect(r(18) = uexp and w(17) = uexp, what & ": UNSURE " & std_logic'image(r(18)) & " / word 201 bit 17 "
                   & std_logic'image(w(17)) & ", expected " & std_logic'image(uexp) & " (margin "
                   & integer'image(m1 - m2) & ")");
            -- outputs straight from nn_core, as 'nncore cam' reads them
            tb_own <= '1';
            wait until rising_edge(clk);
            for o in 0 to 9 loop
                nn_rd(16#2000# + 16#800# * nbuf + 4 * o, w);
                y := to_integer(signed(w));
                expect(y = g_out(k, o), what & ": y[" & integer'image(o) & "] = "
                       & integer'image(y) & ", golden " & integer'image(g_out(k, o)));
            end loop;
            tb_own <= '0';
            cam_rd(R_COUNT, w);
            expect(to_integer(unsigned(w)) = fed,
                   what & ": NN_COUNT " & integer'image(to_integer(unsigned(w)))
                   & ", expected " & integer'image(fed));
            cam_rd(R_STATUS, w);
            expect(w(8) = '0' and w(9) = '0', what & ": CONFLICT/MISMATCH set");
        end procedure;

        -- u(x, y) = v(x - dx, y - dy), 0 outside; lost = a nonzero pixel left the grid
        procedure shift_img(v : img_t; dx, dy : integer; u : out img_t; lost : out boolean) is
            variable sx, sy : integer;
        begin
            lost := false;
            for i in 0 to 783 loop
                sx := i mod 28 - dx;
                sy := i / 28 - dy;
                if sx >= 0 and sx < 28 and sy >= 0 and sy < 28 then
                    u(i) := v(sy * 28 + sx);
                else
                    u(i) := 0;
                end if;
                sx := i mod 28 + dx;
                sy := i / 28 + dy;
                if v(i) /= 0 and not (sx >= 0 and sx < 28 and sy >= 0 and sy < 28) then
                    lost := true;
                end if;
            end loop;
        end procedure;

        -- CENTER reference: dx = 14 - round(SX / S), dy = 14 - round(SY / S) (half up)
        procedure center_shift(v : img_t; dx, dy : out integer) is
            variable s, sx, sy : natural := 0;
        begin
            for i in 0 to 783 loop
                s  := s + v(i);
                sx := sx + (i mod 28) * v(i);
                sy := sy + (i / 28) * v(i);
            end loop;
            if s = 0 then
                dx := 0; dy := 0;
            else
                dx := 14 - (sx + s / 2) / s; dy := 14 - (sy + s / 2) / s;
            end if;
        end procedure;

        -- SCALE reference (sw/include/cam_scale.h): longer box side to 20 pixels
        function ovl(s, len, j : integer) return integer is
            variable lo, hi : integer;
        begin
            lo := s;
            if 20 * j > lo then lo := 20 * j; end if;
            hi := s + len;
            if 20 * j + 20 < hi then hi := 20 * j + 20; end if;
            if hi > lo then return hi - lo; else return 0; end if;
        end function;
        procedure scale_img(v : img_t; u : out img_t; bx, by, bw, bh : out integer) is
            variable xa, xb, ya, yb, w, h, l, l2 : integer;
            variable sx, sy, jx0, iy0, acc, oy  : integer;
        begin
            xa := 28; xb := -1; ya := 28; yb := -1;
            for i in 0 to 783 loop
                if v(i) /= 0 then
                    if i mod 28 < xa then xa := i mod 28; end if;
                    if i mod 28 > xb then xb := i mod 28; end if;
                    if i / 28 < ya then ya := i / 28; end if;
                    if i / 28 > yb then yb := i / 28; end if;
                end if;
            end loop;
            u := (others => 0);
            bx := 0; by := 0; bw := 0; bh := 0;
            if xb < 0 then
                return;
            end if;
            w := xb - xa + 1;
            h := yb - ya + 1;
            if w > h then l := w; else l := h; end if;
            l2 := l * l;
            bx := xa; by := ya; bw := w; bh := h;
            for ky in 0 to 27 loop
                sy := 20 * ya + 10 * h + (ky - 14) * l;
                if sy < 0 then iy0 := -1; else iy0 := sy / 20; end if;
                for kx in 0 to 27 loop
                    sx := 20 * xa + 10 * w + (kx - 14) * l;
                    if sx < 0 then jx0 := -1; else jx0 := sx / 20; end if;
                    acc := 0;
                    for i in iy0 to iy0 + 2 loop
                        if i >= 0 and i < 28 then
                            oy := ovl(sy, l, i);
                            for j in jx0 to jx0 + 2 loop
                                if j >= 0 and j < 28 then
                                    acc := acc + oy * ovl(sx, l, j) * v(i * 28 + j);
                                end if;
                            end loop;
                        end if;
                    end loop;
                    u(ky * 28 + kx) := (acc + l2 / 2) / l2;
                end loop;
            end loop;
        end procedure;

        -- SCALE + CENTER frame: expected image, shift (word 201) and box (word 202)
        procedure scale_check(frame : img_t; thr : natural; what : string) is
            variable v, u, c        : img_t;
            variable bx, by, bw, bh : integer;
            variable sdx, sdy       : integer;
            variable lst            : boolean;
            variable w              : word_t;
        begin
            v := frame;
            for i in 0 to 783 loop
                if v(i) < thr then v(i) := 0; end if;
            end loop;
            scale_img(v, u, bx, by, bw, bh);
            center_shift(u, sdx, sdy);
            shift_img(u, sdx, sdy, c, lst);
            cam_wr(R_THRESH, std_logic_vector(to_unsigned(thr, 32)));
            cam_wr(R_CTRL, x"0000001B");                  -- FEED + MANUAL + CENTER + SCALE
            cam_rd(R_CTRL, w);
            expect(w(4) = '1', what & ": CTRL.SCALE reads 0");
            run_frame(frame, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, what & ": SEQ did not advance");
            check_result(c, 0, what);
            cam_rd(R_IMAGE + 4 * 201, w);
            expect(w(31) = '1' and to_integer(signed(w(24 downto 20))) = sdx
                   and to_integer(signed(w(29 downto 25))) = sdy,
                   what & ": result word 201 = 0x" & to_hstring(w) & ", expected dx "
                   & integer'image(sdx) & ", dy " & integer'image(sdy));
            cam_rd(R_IMAGE + 4 * 202, w);
            expect(w(31) = '1' and to_integer(unsigned(w(28 downto 24))) = by
                   and to_integer(unsigned(w(20 downto 16))) = bx
                   and to_integer(unsigned(w(12 downto 8))) = bh
                   and to_integer(unsigned(w(4 downto 0))) = bw,
                   what & ": box word 202 = 0x" & to_hstring(w) & ", expected x0 "
                   & integer'image(bx) & ", y0 " & integer'image(by) & ", "
                   & integer'image(bw) & "x" & integer'image(bh));
            report what & ": box " & integer'image(bw) & "x" & integer'image(bh) & " at "
                & integer'image(bx) & "," & integer'image(by) & ", shift "
                & integer'image(sdx) & "," & integer'image(sdy);
        end procedure;

        -- MULTI (feeder 2e): segments = runs of columns with ink (after the threshold), boxes
        -- of at least min side 6; the leftmost one's image must match the reference of SCALE
        -- + CENTER on the frame with only that segment's columns, DIGITS must hold the count
        procedure multi_check(frame : img_t; thr : natural; nexp : natural; what : string) is
            variable v, vl, u, c    : img_t;
            variable bx, by, bw, bh : integer;
            variable sdx, sdy       : integer;
            variable lst            : boolean;
            variable w              : word_t;
            variable colnz          : boolean;
            variable nrun           : natural := 0;
            variable x0, x1, ya, yb : integer;
            variable l0, l1         : integer := -1;     -- leftmost kept segment
            variable inrun          : boolean := false;
        begin
            v := frame;
            for i in 0 to 783 loop
                if v(i) < thr then v(i) := 0; end if;
            end loop;
            x0 := 0; ya := 0; yb := 0;
            for x in 0 to 28 loop
                colnz := false;
                if x < 28 then
                    for y in 0 to 27 loop
                        if v(y * 28 + x) /= 0 then
                            if not colnz and not inrun then ya := y; yb := y; end if;
                            if not colnz then
                                if y < ya then ya := y; end if;
                            end if;
                            if y > yb then yb := y; end if;
                            colnz := true;
                        end if;
                    end loop;
                end if;
                if colnz and not inrun then
                    inrun := true;
                    x0 := x;
                elsif not colnz and inrun then
                    inrun := false;
                    x1 := x - 1;
                    if (x1 - x0 + 1 >= 6 or yb - ya + 1 >= 6) and nrun < 4 then
                        if l0 < 0 then l0 := x0; l1 := x1; end if;
                        nrun := nrun + 1;
                    end if;
                end if;
            end loop;
            expect(nrun = nexp, what & ": " & integer'image(nrun) & " segments in the reference, expected "
                   & integer'image(nexp));
            vl := (others => 0);
            for i in 0 to 783 loop
                if i mod 28 >= l0 and i mod 28 <= l1 then vl(i) := v(i); end if;
            end loop;
            scale_img(vl, u, bx, by, bw, bh);
            center_shift(u, sdx, sdy);
            shift_img(u, sdx, sdy, c, lst);
            cam_wr(R_THRESH, std_logic_vector(to_unsigned(thr, 32)));
            cam_wr(R_CTRL, x"0000005B");                  -- FEED + MANUAL + CENTER + SCALE + MULTI
            cam_rd(R_CTRL, w);
            expect(w(6) = '1', what & ": CTRL.MULTI reads 0");
            run_frame(frame, false);
            seq := seq + 1;
            fed := fed + nexp;                            -- one inference per segment
            wait_seq(seq, ok);
            expect(ok, what & ": SEQ did not advance");
            check_result(c, 0, what);
            cam_rd(R_IMAGE + 4 * 202, w);
            expect(w(31) = '1' and to_integer(unsigned(w(28 downto 24))) = by
                   and to_integer(unsigned(w(20 downto 16))) = bx
                   and to_integer(unsigned(w(12 downto 8))) = bh
                   and to_integer(unsigned(w(4 downto 0))) = bw,
                   what & ": box word 202 = 0x" & to_hstring(w) & ", expected the leftmost segment x0 "
                   & integer'image(bx) & ", y0 " & integer'image(by) & ", "
                   & integer'image(bw) & "x" & integer'image(bh));
            cam_rd(R_DIGITS, w);
            expect(w(31) = '1' and to_integer(unsigned(w(30 downto 28))) = nexp,
                   what & ": DIGITS = 0x" & to_hstring(w) & ", expected " & integer'image(nexp) & " digits");
            cam_rd(R_IMAGE + 4 * 203, d2);
            expect(d2 = w, what & ": word 203 = 0x" & to_hstring(d2) & ", DIGITS 0x" & to_hstring(w));
            cam_rd(R_COUNT, w);
            expect(to_integer(unsigned(w)) = fed, what & ": NN_COUNT " & integer'image(to_integer(unsigned(w)))
                   & ", expected " & integer'image(fed));
            report what & ": " & integer'image(nrun) & " digits, DIGITS 0x" & to_hstring(d2)
                & ", leftmost box " & integer'image(bw) & "x" & integer'image(bh);
        end procedure;

        variable img, blank : img_t := (others => 0);
        variable img_s, img_c, img_sp : img_t;
        variable kk         : natural;
        variable q          : natural;
        variable cdx, cdy   : integer;
        variable gdx, gdy   : integer;
        variable lost       : boolean;
        variable img_b      : img_t;
        constant THR        : natural := 100;
        constant BAND       : natural := 80;       -- background band value, below THR
    begin
        -- inverse of the normalisation (v -> Q8.8 input), to recover MNIST pixels
        for p in 0 to 255 loop
            q := (256 * (10000 * p + 25245) + 1262250) / 2524500;
            inv(q) := p;
        end loop;
        load_golden;
        for k in 1 to n_vec loop
            ok := true;
            for i in 0 to 783 loop
                if g_in(k, i) < 0 or g_in(k, i) > 1023 then
                    ok := false;
                elsif inv(g_in(k, i)) < 0 then
                    ok := false;
                end if;
            end loop;
            if ok and n_mnist < 32 then
                mnist(n_mnist) := k;
                n_mnist := n_mnist + 1;
            end if;
        end loop;
        report "golden.txt: " & integer'image(n_vec) & " vectors, "
            & integer'image(n_mnist) & " MNIST images";
        expect(n_mnist >= 2, "need MNIST images in " & GOLDEN);

        wait for 10 * CLK_PERIOD;
        wait until rising_edge(clk);
        rst <= '0';
        wait until rising_edge(clk);

        cam_rd(R_ID, d);
        expect(d = x"43414D31", "ID = 0x" & to_hstring(d));

        -- Sensor reset and I2C init
        for t in 1 to 2000 loop
            cam_rd(R_STATUS, d);
            exit when d(0) = '1';
            wait for 1 us;
        end loop;
        expect(d(0) = '1' and d(1) = '1' and d(2) = '0',
               "init: STATUS = 0x" & to_hstring(d) & " (want CFG_DONE, ID_OK, no NACK)");
        cam_rd(R_CHIP, d);
        expect(d(15 downto 0) = x"1801", "CHIP_ID = 0x" & to_hstring(d));
        expect(regs(16#03#) = x"077F" and regs(16#04#) = x"09FF" and regs(16#22#) = x"0013"
               and regs(16#23#) = x"0033", "window / binning registers");
        expect(regs(16#09#) = std_logic_vector(to_unsigned(SHUTTER, 16)),
               "SHUTTER_WIDTH_LOWER = 0x" & to_hstring(regs(16#09#)));
        expect(regs(16#35#) = x"0011", "GLOBAL_GAIN = 0x" & to_hstring(regs(16#35#)));
        expect(regs(16#20#) = x"C040", "READ_MODE_2 = 0x" & to_hstring(regs(16#20#)));
        expect(regs(16#10#) = x"0053" and regs(16#11#) = std_logic_vector(to_unsigned(PLL1, 16)) and regs(16#12#) = x"0003",
               "sensor PLL registers (75 MHz)");

        -- Host I2C access through the I2C register
        cam_wr(R_I2C, x"00350018");                       -- write reg 0x35 = 0x0018
        for t in 1 to 500 loop
            cam_rd(R_I2C, d);
            exit when d(31) = '0';
            wait for 1 us;
        end loop;
        expect(d(31) = '0' and d(16) = '0', "I2C write: busy/NACK, I2C = 0x" & to_hstring(d));
        expect(regs(16#35#) = x"0018", "I2C write: reg 0x35 = 0x" & to_hstring(regs(16#35#)));
        cam_wr(R_I2C, x"80090000");                       -- read reg 0x09
        wait until rising_edge(clk);
        for t in 1 to 500 loop
            cam_rd(R_I2C, d);
            exit when d(31) = '0';
            wait for 1 us;
        end loop;
        expect(d(31) = '0' and d(15 downto 0) = std_logic_vector(to_unsigned(SHUTTER, 16)),
               "I2C read: I2C = 0x" & to_hstring(d));

        golden_img(mnist(0), img);

        -- Feed off: the frame is measured but not classified
        if not QUICK then
            run_frame(img, false);
            wait for 200 us;
            cam_rd(R_GEOM, d);
            expect(to_integer(unsigned(d(15 downto 0))) = NP and to_integer(unsigned(d(31 downto 16))) = NL,
                   "GEOMETRY = 0x" & to_hstring(d));
            cam_rd(R_STATUS, d);
            expect(d(6) = '1', "GEOM_OK not set");
            cam_rd(R_FRAMES, d);
            expect(d = x"00010001", "FRAMES = 0x" & to_hstring(d) & " after one frame");
            cam_rd(R_SEQ, d);
            expect(unsigned(d) = 0, "SEQ changed with FEED = 0");
            cam_rd(R_SMIN, d);
            expect(to_integer(unsigned(d)) = sum_of(img_max(img)),
                   "SUM_MIN = " & integer'image(to_integer(unsigned(d))));
            cam_rd(R_SMAX, d);
            expect(to_integer(unsigned(d)) = sum_of(img_min(img)),
                   "SUM_MAX = " & integer'image(to_integer(unsigned(d))));
        end if;

        -- Manual levels: one golden image per frame
        cam_wr(R_BLACK, std_logic_vector(to_unsigned(BLACK, 32)));
        cam_wr(R_WHITE, std_logic_vector(to_unsigned(WHITE, 32)));
        cam_wr(R_CTRL, x"00000003");                      -- FEED + MANUAL
        for n in 0 to N_IMAGES - 1 loop
            kk := mnist(n mod n_mnist);
            golden_img(kk, img);
            run_frame(img, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, "manual, vector " & integer'image(kk) & ": SEQ did not advance");
            check_result(img, kk, "manual, vector " & integer'image(kk));
        end loop;

        -- Auto levels (frame min/max) on an image with both 0 and 255
        cam_wr(R_CTRL, x"00000001");                      -- FEED
        for n in 0 to n_mnist - 1 loop
            kk := mnist(n);
            golden_img(kk, img);
            ok := false;
            for i in 0 to 783 loop
                if img(i) = 255 then ok := true; end if;
            end loop;
            exit when ok;
        end loop;
        run_frame(img, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "auto, vector " & integer'image(kk) & ": SEQ did not advance");
        check_result(img, kk, "auto, vector " & integer'image(kk));

        -- CENTER, manual levels: a golden digit moved by (+3, -2) must come back
        -- to the centred reference (= the golden image if that is already centred)
        kk := mnist(0);
        golden_img(kk, img);
        center_shift(img, gdx, gdy);
        shift_img(img, 3, -2, img_s, lost);
        expect(not lost, "center: test digit does not fit when shifted");
        center_shift(img_s, cdx, cdy);
        shift_img(img_s, cdx, cdy, img_c, lost);
        cam_wr(R_CTRL, x"0000000B");                      -- FEED + MANUAL + CENTER
        run_frame(img_s, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "center: SEQ did not advance");
        if gdx = 0 and gdy = 0 then
            check_result(img_c, kk, "center, vector " & integer'image(kk));
        else
            check_result(img_c, 0, "center, vector " & integer'image(kk));
        end if;
        cam_rd(R_IMAGE + 4 * 201, d);
        expect(d(31) = '1' and to_integer(signed(d(24 downto 20))) = cdx
               and to_integer(signed(d(29 downto 25))) = cdy,
               "center: result word 201 = 0x" & to_hstring(d) & ", expected dx "
               & integer'image(cdx) & ", dy " & integer'image(cdy));
        report "center: golden shift " & integer'image(gdx) & "," & integer'image(gdy)
            & ", frame shift " & integer'image(cdx) & "," & integer'image(cdy);

        -- THRESHOLD + CENTER, manual levels: a gray band (BAND < THR) along the left
        -- and bottom edges would pull the centre of mass; the threshold must clear it
        -- together with the digit's own pixels below THR, before the moments
        kk := mnist(0);
        golden_img(kk, img);
        shift_img(img, 3, -2, img_s, lost);
        img_b := img_s;
        for i in 0 to 783 loop
            if (i mod 28 < 3 or i / 28 >= 25) and img_b(i) = 0 then
                img_b(i) := BAND;
            end if;
        end loop;
        for i in 0 to 783 loop                            -- reference: threshold, then centre
            if img_s(i) < THR then img_s(i) := 0; end if;
        end loop;
        center_shift(img_s, cdx, cdy);
        shift_img(img_s, cdx, cdy, img_c, lost);
        cam_wr(R_THRESH, std_logic_vector(to_unsigned(THR, 32)));
        cam_rd(R_THRESH, d);
        expect(to_integer(unsigned(d)) = THR, "threshold: THRESHOLD reads 0x" & to_hstring(d));
        cam_wr(R_CTRL, x"0000000B");                      -- FEED + MANUAL + CENTER
        run_frame(img_b, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "threshold: SEQ did not advance");
        check_result(img_c, 0, "threshold");
        cam_rd(R_IMAGE + 4 * 201, d);
        expect(d(31) = '1' and to_integer(signed(d(24 downto 20))) = cdx
               and to_integer(signed(d(29 downto 25))) = cdy,
               "threshold: result word 201 = 0x" & to_hstring(d) & ", expected dx "
               & integer'image(cdx) & ", dy " & integer'image(cdy));
        report "threshold: frame shift " & integer'image(cdx) & "," & integer'image(cdy);

        -- SCALE + CENTER, manual levels: a golden digit shrunk to 2/3 (nearest
        -- neighbour) at (3, 5) must be scaled back up, and the golden digit itself
        -- (with THRESHOLD) must come out as the reference model says
        kk := mnist(0);
        golden_img(kk, img);
        img_s := (others => 0);
        for i in 0 to 783 loop
            cdx := i mod 28 - 3;
            cdy := i / 28 - 5;
            if cdx >= 0 and cdy >= 0 and (3 * cdx) / 2 < 28 and (3 * cdy) / 2 < 28 then
                img_s(i) := img(((3 * cdy) / 2) * 28 + (3 * cdx) / 2);
            end if;
        end loop;
        scale_check(img_s, 0, "scale, small");
        scale_check(img, THR, "scale, threshold");

        cam_wr(R_THRESH, x"00000000");
        cam_wr(R_CTRL, x"00000001");                      -- FEED, auto levels, no CENTER, no SCALE
        run_frame(img, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "scale off: SEQ did not advance");
        cam_rd(R_IMAGE + 4 * 202, d);
        expect(d = x"00000000", "scale off: box word 202 = 0x" & to_hstring(d));

        -- No digit (feeder step 2d): MIN_DIGIT is box 6, contrast 64 (x16) after reset; a
        -- 3x3 speck (box side 3) is no digit, with both criteria off it counts (only an
        -- empty frame would not); a faint digit (ink / 8: frame contrast about 1/8 of the
        -- full scale, below the default 1024 of 4095) is no digit, with contrast 0 it is one
        cam_rd(R_MINDIG, d);
        expect(d = x"00004006", "no digit: MIN_DIGIT reads 0x" & to_hstring(d));
        img_sp := (others => 0);
        for yy in 12 to 14 loop
            for xx in 12 to 14 loop
                img_sp(yy * 28 + xx) := 255;
            end loop;
        end loop;
        cam_wr(R_THRESH, std_logic_vector(to_unsigned(THR, 32)));
        for pass in 0 to 1 loop
            if pass = 1 then
                cam_wr(R_MINDIG, x"00000000");
            end if;
            run_frame(img_sp, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, "no digit: SEQ did not advance");
            cam_rd(R_RESULT, d);
            cam_rd(R_IMAGE + 4 * 201, d2);
            if pass = 0 then
                expect(d(17) = '1' and d2(30) = '1', "no digit: speck not flagged (RESULT 0x" & to_hstring(d)
                       & ", word 201 0x" & to_hstring(d2) & ")");
            else
                expect(d(17) = '0' and d2(30) = '0', "no digit: speck flagged with MIN_DIGIT 0 (RESULT 0x"
                       & to_hstring(d) & ")");
            end if;
        end loop;
        for i in 0 to 783 loop
            img_sp(i) := img(i) / 8;
        end loop;
        for pass in 0 to 1 loop
            if pass = 0 then
                cam_wr(R_MINDIG, x"00004006");
            else
                cam_wr(R_MINDIG, x"00000006");
            end if;
            run_frame(img_sp, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, "no digit: SEQ did not advance");
            cam_rd(R_RESULT, d);
            if pass = 0 then
                expect(d(17) = '1', "no digit: faint digit not flagged (RESULT 0x" & to_hstring(d) & ")");
            else
                expect(d(17) = '0', "no digit: faint digit flagged with contrast 0 (RESULT 0x" & to_hstring(d) & ")");
            end if;
        end loop;
        cam_wr(R_MINDIG, x"00004006");
        cam_wr(R_THRESH, x"00000000");

        -- Flat field (feeder 1a). a) gains 1.0 (power-up), FLAT + manual levels: a golden
        -- digit stays bit-exact. b) FLAT_CAL on a gray ramp (p = 4x, block sums
        -- (4000 - 60x) per sample): every gain = min(floor(max * 2^13 / s), 65535),
        -- the frame is not classified. c) FLAT on the same ramp: corrected flat, so
        -- the frame has no contrast and is no digit. d) a gain written by the host
        -- reads back, FLAT_INDEX increments.
        kk := mnist(0);
        golden_img(kk, img);
        cam_wr(R_CTRL, x"00000023");                      -- FEED + MANUAL + FLAT
        run_frame(img, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "flat 1.0: SEQ did not advance");
        check_result(img, kk, "flat 1.0, vector " & integer'image(kk));
        for i in 0 to 783 loop
            img_sp(i) := 4 * (i mod 28);
        end loop;
        cam_wr(R_CTRL, x"00000401");                      -- FEED + FLAT_CAL
        run_frame(img_sp, false);
        for t in 1 to 2000 loop
            cam_rd(R_STATUS, d);
            exit when d(16) = '0';
            wait for 1 us;
        end loop;
        expect(d(16) = '0', "flat cal: STATUS.FLAT_CAL still set");
        cam_rd(R_SEQ, d);
        expect(to_integer(unsigned(d)) = seq, "flat cal: the calibration frame was classified");
        cam_wr(R_FIDX, x"00000000");
        wait until rising_edge(clk);                      -- gain RAM read latency
        good := 0;
        for i in 0 to 783 loop
            cam_rd(R_FGAIN, d);
            cdx := (4000 * 8192) / (4000 - 15 * img_sp(i));
            if cdx > 65535 then cdx := 65535; end if;
            if to_integer(unsigned(d(15 downto 0))) /= cdx then
                if good < 5 then
                    report "flat cal: gain " & integer'image(i) & " = " & integer'image(to_integer(unsigned(d(15 downto 0))))
                        & ", expected " & integer'image(cdx) severity error;
                end if;
                good := good + 1;
            end if;
        end loop;
        expect(good = 0, "flat cal: " & integer'image(good) & " gains differ");
        cam_wr(R_CTRL, x"00000021");                      -- FEED + FLAT, auto levels
        run_frame(img_sp, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        expect(ok, "flat on: SEQ did not advance");
        cam_rd(R_RESULT, d);
        expect(d(17) = '1', "flat on: corrected ramp not flagged as no digit (RESULT 0x" & to_hstring(d) & ")");
        cam_wr(R_CTRL, x"00000001");                      -- FEED, FLAT off: the ramp has contrast
        run_frame(img_sp, false);
        seq := seq + 1;
        fed := fed + 1;
        wait_seq(seq, ok);
        cam_rd(R_RESULT, d);
        expect(d(17) = '0', "flat off: ramp flagged as no digit (RESULT 0x" & to_hstring(d) & ")");
        cam_wr(R_FIDX, std_logic_vector(to_unsigned(5, 32)));
        cam_wr(R_FGAIN, x"00001234");
        cam_rd(R_FIDX, d);
        expect(to_integer(unsigned(d)) = 6, "flat: FLAT_INDEX after a write = " & integer'image(to_integer(unsigned(d))));
        cam_wr(R_FIDX, std_logic_vector(to_unsigned(5, 32)));
        wait until rising_edge(clk);                      -- gain RAM read latency
        cam_rd(R_FGAIN, d);
        expect(d(15 downto 0) = x"1234", "flat: written gain reads 0x" & to_hstring(d));

        -- Unsure (feeder 3a): MIN_MARGIN is 640 after reset; with 0x7FFF every result is
        -- unsure (word 201 bit 17 too), with 0 none (check_result checks 640 on every frame)
        cam_rd(R_MARGIN, d);
        expect(d = x"00000280", "unsure: MIN_MARGIN reads 0x" & to_hstring(d));
        kk := mnist(0);
        golden_img(kk, img);
        cam_wr(R_CTRL, x"00000003");                      -- FEED + MANUAL
        for pass in 0 to 1 loop
            if pass = 0 then
                cam_wr(R_MARGIN, x"00007FFF");
            else
                cam_wr(R_MARGIN, x"00000000");
            end if;
            run_frame(img, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, "unsure: SEQ did not advance");
            cam_rd(R_RESULT, d);
            cam_rd(R_IMAGE + 4 * 201, d2);
            if pass = 0 then
                expect(d(18) = '1' and d2(17) = '1', "unsure: MIN_MARGIN 0x7FFF not unsure (RESULT 0x" & to_hstring(d) & ")");
            else
                expect(d(18) = '0' and d2(17) = '0', "unsure: MIN_MARGIN 0 unsure (RESULT 0x" & to_hstring(d) & ")");
            end if;
        end loop;
        cam_wr(R_MARGIN, x"00000280");

        -- Several digits (feeder 2e): two golden digits at half width side by side (empty
        -- columns between them), and one golden digit with MULTI (one segment)
        kk := mnist(0);
        golden_img(kk, img);
        golden_img(mnist(1 mod n_mnist), img_c);
        img_sp := (others => 0);
        for y in 7 to 20 loop
            for x in 0 to 13 loop
                img_sp(y * 28 + x)      := img(2 * (y - 7) * 28 + 2 * x);
                img_sp(y * 28 + 14 + x) := img_c(2 * (y - 7) * 28 + 2 * x);
            end loop;
        end loop;
        cam_wr(R_THRESH, std_logic_vector(to_unsigned(THR, 32)));
        multi_check(img_sp, THR, 2, "multi, two digits");
        multi_check(img, THR, 1, "multi, one digit");
        cam_wr(R_THRESH, x"00000000");
        cam_wr(R_CTRL, x"00000001");

        if not QUICK then
            -- A short line inside the window: frame not published, nothing sent
            cam_rd(R_FRAMES, d);
            good := to_integer(unsigned(d(31 downto 16)));
            run_frame(img, true);
            wait for 200 us;
            cam_rd(R_FRAMES, d);
            expect(to_integer(unsigned(d(31 downto 16))) = good, "short-line frame was published");
            cam_rd(R_SEQ, d);
            expect(to_integer(unsigned(d)) = seq, "short-line frame was classified");

            -- Blank page, auto levels: MIN_RANGE keeps the noise-free image at 0
            run_frame(blank, false);
            seq := seq + 1;
            fed := fed + 1;
            wait_seq(seq, ok);
            expect(ok, "blank: SEQ did not advance");
            check_result(blank, 0, "blank");
            cam_rd(R_RESULT, d);
            expect(d(17) = '1', "blank: not flagged as no digit (RESULT 0x" & to_hstring(d) & ")");

            -- REINIT: sensor reset pulse, registers configured again
            cam_wr(R_CTRL, x"00000100");
            wait until sens_reset_n = '0' for 1 us;
            expect(sens_reset_n = '0', "REINIT: no sensor reset");
            wait until sens_reset_n = '1' for 10 us;
            for t in 1 to 2000 loop
                cam_rd(R_STATUS, d);
                exit when d(0) = '1';
                wait for 1 us;
            end loop;
            expect(d(0) = '1' and d(1) = '1' and d(2) = '0', "REINIT: STATUS = 0x" & to_hstring(d));
            expect(regs(16#09#) = std_logic_vector(to_unsigned(SHUTTER, 16)) and regs(16#35#) = x"0011"
                   and regs(16#10#) = x"0053" and regs(16#11#) = std_logic_vector(to_unsigned(PLL1, 16)) and regs(16#12#) = x"0003",
                   "REINIT: sensor registers not configured again");
        end if;

        if errors = 0 then
            report "PASS: cam_nn_tb (B = " & integer'image(B) & ", " & integer'image(fed)
                & " frames classified bit-exact against golden.txt)" severity note;
        else
            report "cam_nn_tb: " & integer'image(errors) & " check(s) failed" severity error;
        end if;
        sim_end <= true;
        wait;
    end process;
end architecture sim;
