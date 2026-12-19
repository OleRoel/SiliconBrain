-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- d5m_levels + cam_search + the real Clash nn_core of the search network,
-- bit-exact against pytorch/search/scripts/hw_model.py (its main() writes
-- the files of DIR from a grabbed frame):
--   quads.txt   the 320 x 240 quads, one per line
--   levels.txt  "level address value" of all five levels
--   trace.txt   "argmax margin" of every window through the network, in order
--   dets.txt    "digit level cx cy margin" of the published list, slot order
-- 1. one frame of quads into d5m_levels, 2. every level RAM word against
-- levels.txt (read as element j = n mod 8 of an eight-block read from x - j, so
-- every rotation and reads over the left edge are covered), 3. a search (MIN_MARGIN, THRESHOLD as given to hw_model.py):
-- every dbg_valid against trace.txt, the list against dets.txt.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.cam_search_pkg.all;

entity cam_search_tb is
    generic(
        DIR       : string  := "tb_r008";
        MARGIN    : natural := 384;
        THRESHOLD : natural := 96;
        NNFRAC    : natural := 8;       -- nn_core's format: 8 (Q8.8) or 7 (Q1.7, four inputs per word)
        WAITRQ    : natural := 0;       -- > 0: pseudo-random waitrequest on about 1 in WAITRQ cycles
        RDLAT     : positive := 1       -- cycles from an accepted read to its data (more: an interconnect)
    );
end entity cam_search_tb;

architecture sim of cam_search_tb is
    constant TCLK : time := 10 ns;
    constant TPIX : time := 13 ns;
    signal clk, pixclk : std_logic := '0';
    signal rst         : std_logic := '1';
    signal done        : boolean := false;

    signal q_we  : std_logic := '0';
    signal q_x   : unsigned(8 downto 0) := (others => '0');
    signal q_y   : unsigned(7 downto 0) := (others => '0');
    signal q_val : unsigned(9 downto 0) := (others => '0');

    signal tb_rd   : boolean := false;
    signal tb_lvl  : natural range 0 to 4 := 0;
    signal tb_y    : natural range 0 to 255 := 0;
    signal tb_x    : integer range -16 to 511 := 0;
    signal s_lvl   : natural range 0 to 4;
    signal s_y     : natural range 0 to 255;
    signal s_x     : integer range -16 to 511;
    signal rd_lvl  : natural range 0 to 4;
    signal rd_y    : natural range 0 to 255;
    signal rd_x    : integer range -16 to 511;
    signal rd_data : lv8_t;
    type nx_t is array (0 to 4) of natural;
    constant NX : nx_t := (26, 40, 80, 160, 320);

    signal enable, frame_pulse : std_logic := '0';
    signal avm_address   : std_logic_vector(13 downto 0);
    signal avm_read, avm_write : std_logic;
    signal avm_writedata, nn_rdata : std_logic_vector(31 downto 0);
    signal avm_rdv       : std_logic := '0';
    type rdpipe_t is array (0 to RDLAT) of std_logic_vector(32 downto 0);
    signal rdpipe        : rdpipe_t := (others => (others => '0'));   -- [32] valid
    signal rdv1          : std_logic := '0';
    signal m_rdata       : std_logic_vector(31 downto 0);
    signal wrq           : std_logic := '0';
    signal lfsr          : unsigned(15 downto 0) := x"ACE1";
    signal busy, mismatch : std_logic;
    signal seq, cycles   : unsigned(31 downto 0);
    signal n_dets        : unsigned(6 downto 0);
    signal n_run         : unsigned(15 downto 0);
    signal det_idx       : natural range 0 to 47 := 0;
    signal det_a, det_b  : std_logic_vector(31 downto 0);
    signal dbg_valid     : std_logic;
    signal dbg_arg       : unsigned(3 downto 0);
    signal dbg_margin    : unsigned(16 downto 0);
    signal trace_n, trace_err : natural := 0;
begin
    clk    <= not clk after TCLK / 2 when not done;
    pixclk <= not pixclk after TPIX / 2 when not done;

    rd_lvl  <= tb_lvl when tb_rd else s_lvl;
    rd_y    <= tb_y when tb_rd else s_y;
    rd_x    <= tb_x when tb_rd else s_x;

    lv : entity work.d5m_levels
        port map(pixclk => pixclk, q_we => q_we, q_x => q_x, q_y => q_y, q_val => q_val,
                 clk => clk, rd_lvl => rd_lvl, rd_y => rd_y, rd_x => rd_x, rd_data => rd_data);

    dut : entity work.cam_search
        generic map(FRAC => NNFRAC, PACK => 2 + 2 * boolean'pos(NNFRAC = 7), SCORE_SHL => 4 * boolean'pos(NNFRAC = 7))
        port map(clk => clk, rst => rst, enable => enable, frame_pulse => frame_pulse,
                 threshold => to_unsigned(THRESHOLD, 8), min_margin => to_unsigned(MARGIN, 16),
                 lv_lvl => s_lvl, lv_y => s_y, lv_x => s_x, lv_data => rd_data,
                 avm_address => avm_address, avm_read => avm_read, avm_write => avm_write,
                 avm_writedata => avm_writedata, avm_readdata => m_rdata,
                 avm_waitrequest => wrq, avm_readdatavalid => avm_rdv,
                 busy => busy, mismatch => mismatch, seq => seq, n_dets => n_dets,
                 n_run => n_run, cycles => cycles, det_idx => det_idx, det_a => det_a,
                 det_b => det_b, dets_flat => open, dbg_valid => dbg_valid, dbg_arg => dbg_arg,
                 dbg_margin => dbg_margin);

    core : entity work.nn_core
        port map(clk => clk, reset => rst, avs_address => avm_address(13 downto 2),
                 avs_read => avm_read and not wrq, avs_write => avm_write and not wrq,
                 avs_writedata => avm_writedata,
                 avs_readdata => nn_rdata);

    -- waitrequest as an interconnect may give it: the master holds its command meanwhile
    wrq_gen : process(clk)
    begin
        if rising_edge(clk) then
            lfsr <= lfsr(14 downto 0) & (lfsr(15) xor lfsr(13) xor lfsr(12) xor lfsr(10));
        end if;
    end process;
    wrq <= '1' when WAITRQ > 0 and to_integer(lfsr(7 downto 0)) mod WAITRQ = 0 else '0';

    rdv : process(clk)
    begin
        if rising_edge(clk) then
            rdv1   <= avm_read and not wrq;
            rdpipe(1) <= rdv1 & nn_rdata;
            for k in 2 to RDLAT loop
                rdpipe(k) <= rdpipe(k - 1);
            end loop;
        end if;
    end process;

    avm_rdv <= rdv1 when RDLAT = 1 else rdpipe(RDLAT - 1)(32);
    m_rdata <= nn_rdata when RDLAT = 1 else rdpipe(RDLAT - 1)(31 downto 0);

    -- every window through the network against trace.txt
    trace_chk : process(clk)
        file f     : text;
        variable l : line;
        variable a, m : integer;
        variable opened : boolean := false;
    begin
        if rising_edge(clk) and dbg_valid = '1' then
            if not opened then
                file_open(f, DIR & "/trace.txt", read_mode);
                opened := true;
            end if;
            if endfile(f) then
                report "window " & integer'image(trace_n) & ": more windows than trace.txt" severity error;
                trace_err <= trace_err + 1;
            else
                readline(f, l); read(l, a); read(l, m);
                if to_integer(dbg_arg) /= a or to_integer(dbg_margin) /= m then
                    if trace_err < 10 then
                        report "window " & integer'image(trace_n) & ": argmax "
                            & integer'image(to_integer(dbg_arg)) & " margin "
                            & integer'image(to_integer(dbg_margin)) & ", expected "
                            & integer'image(a) & " " & integer'image(m) severity error;
                    end if;
                    trace_err <= trace_err + 1;
                end if;
            end if;
            if trace_n mod 200 = 199 then
                report "window " & integer'image(trace_n + 1) & " ok so far: "
                    & integer'image(trace_n + 1 - trace_err);
            end if;
            trace_n <= trace_n + 1;
        end if;
    end process;

    feed : process
        file f     : text;
        variable l : line;
        variable v : integer;
    begin
        file_open(f, DIR & "/quads.txt", read_mode);
        wait for 5 * TPIX;
        for y in 0 to 239 loop
            for x in 0 to 319 loop
                readline(f, l); read(l, v);
                wait until rising_edge(pixclk);
                q_we  <= '1';
                q_x   <= to_unsigned(x, 9);
                q_y   <= to_unsigned(y, 8);
                q_val <= to_unsigned(v, 10);
                wait until rising_edge(pixclk);
                q_we  <= '0';
            end loop;
            for k in 1 to 20 loop                       -- line blanking
                wait until rising_edge(pixclk);
            end loop;
        end loop;
        file_close(f);
        wait;
    end process;

    main : process
        file f     : text;
        variable l : line;
        variable lvn, ad, v, errs, n : integer;
        variable dg, dl, cx, cy, sc : integer;
        variable t0 : time;
    begin
        wait for 10 * TCLK;
        wait until rising_edge(clk);
        rst <= '0';
        wait for 240 * 340 * 2 * TPIX + 1 us;

        -- 2. level RAMs
        errs := 0;
        n    := 0;
        tb_rd <= true;
        file_open(f, DIR & "/levels.txt", read_mode);
        while not endfile(f) loop
            readline(f, l); read(l, lvn); read(l, ad); read(l, v);
            wait until rising_edge(clk);
            tb_lvl  <= lvn;
            tb_y    <= ad / NX(lvn);
            tb_x    <= ad mod NX(lvn) - n mod 8;
            wait until rising_edge(clk);
            wait until rising_edge(clk);
            wait until rising_edge(clk);
            if to_integer(rd_data(n mod 8)) /= v then
                if errs < 10 then
                    report "level " & integer'image(lvn) & " address " & integer'image(ad) & ": "
                        & integer'image(to_integer(rd_data(n mod 8))) & ", expected " & integer'image(v)
                        severity error;
                end if;
                errs := errs + 1;
            end if;
            n := n + 1;
        end loop;
        file_close(f);
        tb_rd <= false;
        report "levels: " & integer'image(n) & " words, " & integer'image(errs) & " errors";
        assert errs = 0 report "FAIL: level RAMs" severity failure;

        -- 3. search
        wait until rising_edge(clk);
        enable      <= '1';
        frame_pulse <= '1';
        t0 := now;
        wait until rising_edge(clk);
        frame_pulse <= '0';
        wait until seq = 1 or mismatch = '1' for 100 ms;
        assert mismatch = '0' report "FAIL: mismatch (core is not 784 -> 11 in NNFRAC)" severity failure;
        assert seq = 1 report "FAIL: search did not finish" severity failure;
        report "search: " & integer'image(to_integer(n_run)) & " windows through the network, "
            & integer'image(to_integer(cycles)) & " cycles ("
            & integer'image(to_integer(cycles) / to_integer(n_run)) & " per window), "
            & integer'image(to_integer(n_dets)) & " detections";
        assert trace_err = 0 report "FAIL: " & integer'image(trace_err) & " windows differ"
            severity failure;
        file_open(f, DIR & "/trace.txt", read_mode);
        n := 0;
        while not endfile(f) loop readline(f, l); n := n + 1; end loop;
        file_close(f);
        assert n = trace_n and n = to_integer(n_run)
            report "FAIL: " & integer'image(trace_n) & " windows, expected " & integer'image(n)
            severity failure;

        -- the list, slot order
        file_open(f, DIR & "/dets.txt", read_mode);
        n := 0;
        for k in 0 to 31 loop
            det_idx <= k;
            wait until rising_edge(clk);
            wait until rising_edge(clk);
            if det_a(31) = '1' then
                assert not endfile(f) report "FAIL: more detections than dets.txt" severity failure;
                readline(f, l); read(l, dg); read(l, dl); read(l, cx); read(l, cy); read(l, sc);
                report "detection " & integer'image(k) & ": digit "
                    & integer'image(to_integer(unsigned(det_a(27 downto 24)))) & " level "
                    & integer'image(to_integer(unsigned(det_a(30 downto 28)))) & " at ("
                    & integer'image(to_integer(unsigned(det_a(10 downto 0)))) & ", "
                    & integer'image(to_integer(unsigned(det_a(21 downto 11)))) & ") margin "
                    & integer'image(to_integer(unsigned(det_b(16 downto 0))));
                assert to_integer(unsigned(det_a(27 downto 24))) = dg
                   and to_integer(unsigned(det_a(30 downto 28))) = dl
                   and to_integer(unsigned(det_a(10 downto 0))) = cx
                   and to_integer(unsigned(det_a(21 downto 11))) = cy
                   and to_integer(unsigned(det_b(16 downto 0))) = sc
                    report "FAIL: detection " & integer'image(k) & " differs, expected digit "
                        & integer'image(dg) & " level " & integer'image(dl) & " at ("
                        & integer'image(cx) & ", " & integer'image(cy) & ") margin "
                        & integer'image(sc) severity failure;
                n := n + 1;
            end if;
        end loop;
        assert endfile(f) report "FAIL: fewer detections than dets.txt" severity failure;
        file_close(f);
        assert n = to_integer(n_dets) report "FAIL: n_dets" severity failure;

        report "PASS: cam_search_tb " & DIR & ": levels, " & integer'image(trace_n)
            & " windows and " & integer'image(n) & " detections bit-exact";
        done <= true;
        wait;
    end process;
end architecture sim;
